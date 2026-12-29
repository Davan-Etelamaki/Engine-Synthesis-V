// Scope: Lossless GDN state codec, green-context trio, graph PDL flush, and split-KV GQA verify tests.
// Targets: es_gdn_state_lossless_{encode,decode}_f32, es_green_ctx_{create,destroy}_trio,
//   es_graph_add_deps_flushed, es_kv_gqa_splitkv_verify_f16.
// Invariants: lossless bit-exact state roundtrip, ULP/max_err bounds vs CPU ref.
#include "es_kernels/common.h"
#include "es_kernels/gdn.h"
#include "es_kernels/kv_attn.h"

#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

extern "C" {

es_status_t es_green_ctx_create_trio(
    int32_t transfer_sms,
    int32_t aux_sms,
    int32_t coscheduled_sm_count,
    es_stream_t* out_compute_stream,
    es_stream_t* out_transfer_stream,
    es_stream_t* out_aux_stream,
    int32_t* out_active,
    int32_t* out_compute_sms,
    int32_t* out_transfer_sms,
    int32_t* out_aux_sms);

es_status_t es_green_ctx_destroy_trio(
    es_stream_t compute_stream,
    es_stream_t transfer_stream,
    es_stream_t aux_stream);

es_status_t es_graph_add_deps_flushed(
    es_graph_t graph,
    const es_graph_node_t* from_nodes,
    const es_graph_node_t* to_nodes,
    const int32_t* edge_types,
    int32_t num_deps,
    int32_t* out_flush_count);

es_status_t es_gdn_state_lossless_encode_f32(
    const float* d_states,
    void* d_packets,
    uint32_t* d_packet_sizes,
    int32_t num_matrices,
    int32_t packet_stride_bytes,
    es_stream_t stream);

es_status_t es_gdn_state_lossless_decode_f32(
    const void* d_packets,
    float* d_states_out,
    int32_t* d_matrix_status,
    int32_t num_matrices,
    int32_t packet_stride_bytes,
    int32_t verify_crc_sync,
    es_stream_t stream);

es_status_t es_kv_gqa_splitkv_verify_f16(
    const void* q,
    const void* k_prefix,
    const void* v_prefix,
    const void* k_verify,
    const void* v_verify,
    const uint64_t* d_tree_mask,
    float* d_split_out,
    float* d_split_lse,
    void* out,
    float* out_lse,
    int32_t bsz,
    int32_t verify_len,
    int32_t prefix_len,
    int32_t num_q_heads,
    int32_t num_kv_heads,
    int32_t head_dim,
    int32_t num_prefix_splits,
    float sm_scale,
    es_stream_t stream);

}  // extern "C"

#define CUDA_CHECK(call)                                                      \
    do {                                                                      \
        cudaError_t _err = (call);                                            \
        if (_err != cudaSuccess) {                                            \
            std::fprintf(stderr, "CUDA error %s:%d: %s\n", __FILE__,          \
                         __LINE__, cudaGetErrorString(_err));                 \
            std::exit(1);                                                     \
        }                                                                     \
    } while (0)

#define REQUIRE(cond, msg)                                                    \
    do {                                                                      \
        if (!(cond)) {                                                        \
            std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, msg);\
            std::exit(1);                                                     \
        }                                                                     \
    } while (0)

namespace {

struct Xorshift32 {
    uint32_t s;
    explicit Xorshift32(uint32_t seed) : s(seed ? seed : 1u) {}
    uint32_t next_u32() {
        uint32_t x = s;
        x ^= x << 13;
        x ^= x >> 17;
        x ^= x << 5;
        s = x;
        return x;
    }
    float next_f32(float lo = -1.0f, float hi = 1.0f) {
        float u = static_cast<float>(next_u32() & 0x00FFFFFFu) * (1.0f / 16777216.0f);
        return lo + u * (hi - lo);
    }
};

__global__ void scale_add_kernel(float* data, int n, float mul, float add) {
    int i = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    if (i < n) {
        data[i] = data[i] * mul + add;
    }
}

__global__ void pdl_trigger_scale_add_kernel(float* data, int n, float mul, float add) {
    int i = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    if (i < n) {
        data[i] = data[i] * mul + add;
    }
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
    cudaTriggerProgrammaticLaunchCompletion();
#endif
}

__global__ void pdl_wait_scale_add_kernel(float* data, int n, float mul, float add) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
    cudaGridDependencySynchronize();
#endif
    int i = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    if (i < n) {
        data[i] = data[i] * mul + add;
    }
}

void test_green_ctx_trio() {
    std::printf("[green_ctx_trio] Testing es_green_ctx_create_trio / es_green_ctx_destroy_trio...\n");

    // Negative controls: invalid args.
    es_stream_t s0 = nullptr;
    es_stream_t s1 = nullptr;
    es_stream_t s2 = nullptr;
    REQUIRE(es_green_ctx_create_trio(8, 8, 16, nullptr, &s1, &s2, nullptr, nullptr, nullptr, nullptr) == ES_ERR_INVALID_ARG,
            "expected ES_ERR_INVALID_ARG on null out_compute_stream");
    REQUIRE(es_green_ctx_create_trio(-1, 8, 16, &s0, &s1, &s2, nullptr, nullptr, nullptr, nullptr) == ES_ERR_INVALID_ARG,
            "expected ES_ERR_INVALID_ARG on negative transfer_sms");
    REQUIRE(es_green_ctx_create_trio(8, -4, 16, &s0, &s1, &s2, nullptr, nullptr, nullptr, nullptr) == ES_ERR_INVALID_ARG,
            "expected ES_ERR_INVALID_ARG on negative aux_sms");
    REQUIRE(es_green_ctx_create_trio(8, 8, -2, &s0, &s1, &s2, nullptr, nullptr, nullptr, nullptr) == ES_ERR_INVALID_ARG,
            "expected ES_ERR_INVALID_ARG on negative coscheduled_sm_count");

    int32_t active = -1;
    int32_t comp_sms = 0, xfer_sms = 0, aux_sms = 0;
    es_status_t st = es_green_ctx_create_trio(
        8, 8, 16, &s0, &s1, &s2, &active, &comp_sms, &xfer_sms, &aux_sms);
    REQUIRE(st == ES_OK, "es_green_ctx_create_trio failed");
    REQUIRE(s0 != nullptr && s1 != nullptr && s2 != nullptr, "trio streams must be non-null");
    REQUIRE(s0 != s1 && s1 != s2 && s0 != s2, "trio streams must be distinct");
    REQUIRE(active >= 0 && active <= 2, "active mode must be in [0, 2]");
    if (active == 0) {
        REQUIRE(comp_sms == 0 && xfer_sms == 0 && aux_sms == 0,
                "fallback mode (active == 0) must report zero SM counts");
    } else {
        REQUIRE(comp_sms > 0 && xfer_sms > 0 && aux_sms > 0,
                "SM counts must be positive when green contexts are active");
    }

    // Execute kernels on all 3 streams and verify exact results.
    constexpr int kN = 256;
    float* d_buf = nullptr;
    CUDA_CHECK(cudaMalloc(&d_buf, 3 * kN * sizeof(float)));
    CUDA_CHECK(cudaMemset(d_buf, 0, 3 * kN * sizeof(float)));

    scale_add_kernel<<<1, kN, 0, reinterpret_cast<cudaStream_t>(s0)>>>(d_buf + 0 * kN, kN, 1.0f, 11.0f);
    scale_add_kernel<<<1, kN, 0, reinterpret_cast<cudaStream_t>(s1)>>>(d_buf + 1 * kN, kN, 1.0f, 22.0f);
    scale_add_kernel<<<1, kN, 0, reinterpret_cast<cudaStream_t>(s2)>>>(d_buf + 2 * kN, kN, 1.0f, 33.0f);
    CUDA_CHECK(cudaStreamSynchronize(reinterpret_cast<cudaStream_t>(s0)));
    CUDA_CHECK(cudaStreamSynchronize(reinterpret_cast<cudaStream_t>(s1)));
    CUDA_CHECK(cudaStreamSynchronize(reinterpret_cast<cudaStream_t>(s2)));

    std::vector<float> h_buf(3 * kN);
    CUDA_CHECK(cudaMemcpy(h_buf.data(), d_buf, 3 * kN * sizeof(float), cudaMemcpyDeviceToHost));
    for (int i = 0; i < kN; ++i) {
        REQUIRE(h_buf[i] == 11.0f, "compute stream output mismatch");
        REQUIRE(h_buf[kN + i] == 22.0f, "transfer stream output mismatch");
        REQUIRE(h_buf[2 * kN + i] == 33.0f, "aux stream output mismatch");
    }

    CUDA_CHECK(cudaFree(d_buf));
    REQUIRE(es_green_ctx_destroy_trio(s0, s1, s2) == ES_OK, "es_green_ctx_destroy_trio failed");
    std::printf("  PASS green_ctx_trio: active=%d (compute=%d SMs, transfer=%d SMs, aux=%d SMs)\n",
                active, comp_sms, xfer_sms, aux_sms);
}

void test_graph_pdl_flush() {
    std::printf("[graph_pdl_flush] Testing es_graph_add_deps_flushed...\n");

    int32_t flushes = -1;
    REQUIRE(es_graph_add_deps_flushed(nullptr, nullptr, nullptr, nullptr, 1, &flushes) == ES_ERR_INVALID_ARG,
            "expected ES_ERR_INVALID_ARG on null graph");
    REQUIRE(es_graph_add_deps_flushed(reinterpret_cast<es_graph_t>(1), nullptr, nullptr, nullptr, -1, &flushes) == ES_ERR_INVALID_ARG,
            "expected ES_ERR_INVALID_ARG on negative num_deps");

    constexpr int kN = 128;
    float* d_buf = nullptr;
    CUDA_CHECK(cudaMalloc(&d_buf, kN * sizeof(float)));

    // 1. Homogeneous Default-only batch -> single flush (pass-through).
    {
        cudaGraph_t g_homo = nullptr;
        CUDA_CHECK(cudaGraphCreate(&g_homo, 0));
        int n = kN;
        float m1 = 1.0f, a1 = 1.0f, m2 = 2.0f, a2 = 0.0f, m3 = 1.0f, a3 = 5.0f;
        void* args0[4] = { &d_buf, &n, &m1, &a1 };
        void* args1[4] = { &d_buf, &n, &m2, &a2 };
        void* args2[4] = { &d_buf, &n, &m3, &a3 };
        cudaKernelNodeParams kp[3] = {};
        for (int i = 0; i < 3; ++i) {
            kp[i].func = reinterpret_cast<void*>(scale_add_kernel);
            kp[i].gridDim = dim3(1, 1, 1);
            kp[i].blockDim = dim3(kN, 1, 1);
        }
        kp[0].kernelParams = args0;
        kp[1].kernelParams = args1;
        kp[2].kernelParams = args2;
        cudaGraphNode_t nodes[3] = {};
        for (int i = 0; i < 3; ++i) {
            CUDA_CHECK(cudaGraphAddKernelNode(&nodes[i], g_homo, nullptr, 0, &kp[i]));
        }
        es_graph_node_t from_arr[2] = {
            reinterpret_cast<es_graph_node_t>(nodes[0]),
            reinterpret_cast<es_graph_node_t>(nodes[1])
        };
        es_graph_node_t to_arr[2] = {
            reinterpret_cast<es_graph_node_t>(nodes[1]),
            reinterpret_cast<es_graph_node_t>(nodes[2])
        };
        int32_t types[2] = { 0, 0 };
        REQUIRE(es_graph_add_deps_flushed(reinterpret_cast<es_graph_t>(g_homo), from_arr, to_arr, types, 2, &flushes) == ES_OK,
                "homogeneous add_deps_flushed failed");
        REQUIRE(flushes == 1, "homogeneous batch must flush exactly once");

        // Sabotage arm: invalid edge type 99 must be rejected.
        int32_t bad_types[2] = { 0, 99 };
        REQUIRE(es_graph_add_deps_flushed(reinterpret_cast<es_graph_t>(g_homo), from_arr, to_arr, bad_types, 2, &flushes) == ES_ERR_INVALID_ARG,
                "sabotage arm: invalid edge type must return ES_ERR_INVALID_ARG");
        CUDA_CHECK(cudaGraphDestroy(g_homo));
    }

    int dev = 0, cc_major = 0, cc_minor = 0;
    CUDA_CHECK(cudaGetDevice(&dev));
    CUDA_CHECK(cudaDeviceGetAttribute(&cc_major, cudaDevAttrComputeCapabilityMajor, dev));
    CUDA_CHECK(cudaDeviceGetAttribute(&cc_minor, cudaDevAttrComputeCapabilityMinor, dev));

    // 2. Mixed PDL + non-PDL chain (sm_90+ only; on < sm_90 exercise Default-only chain):
    //    node0 -(Default)-> node1 -(Programmatic PDL | Default)-> node2 -(Default)-> node3
    //    Initial 0.0 -> (+1) = 1.0 -> (*2) = 2.0 -> (+3) = 5.0 -> (*4) = 20.0
    {
        cudaGraph_t g_mix = nullptr;
        CUDA_CHECK(cudaGraphCreate(&g_mix, 0));
        int n = kN;
        float m0 = 1.0f, a0 = 1.0f;
        float m1 = 2.0f, a1 = 0.0f;
        float m2 = 1.0f, a2 = 3.0f;
        float m3 = 4.0f, a3 = 0.0f;
        void* args0[4] = { &d_buf, &n, &m0, &a0 };
        void* args1[4] = { &d_buf, &n, &m1, &a1 };
        void* args2[4] = { &d_buf, &n, &m2, &a2 };
        void* args3[4] = { &d_buf, &n, &m3, &a3 };

        cudaKernelNodeParams kp[4] = {};
        kp[0].func = reinterpret_cast<void*>(scale_add_kernel);
        kp[1].func = reinterpret_cast<void*>(cc_major >= 9 ? pdl_trigger_scale_add_kernel : scale_add_kernel);
        kp[2].func = reinterpret_cast<void*>(cc_major >= 9 ? pdl_wait_scale_add_kernel : scale_add_kernel);
        kp[3].func = reinterpret_cast<void*>(scale_add_kernel);
        kp[0].kernelParams = args0;
        kp[1].kernelParams = args1;
        kp[2].kernelParams = args2;
        kp[3].kernelParams = args3;
        cudaGraphNode_t nodes[4] = {};
        for (int i = 0; i < 4; ++i) {
            kp[i].gridDim = dim3(1, 1, 1);
            kp[i].blockDim = dim3(kN, 1, 1);
            CUDA_CHECK(cudaGraphAddKernelNode(&nodes[i], g_mix, nullptr, 0, &kp[i]));
        }

        es_graph_node_t from_arr[3] = {
            reinterpret_cast<es_graph_node_t>(nodes[0]),
            reinterpret_cast<es_graph_node_t>(nodes[1]),
            reinterpret_cast<es_graph_node_t>(nodes[2])
        };
        es_graph_node_t to_arr[3] = {
            reinterpret_cast<es_graph_node_t>(nodes[1]),
            reinterpret_cast<es_graph_node_t>(nodes[2]),
            reinterpret_cast<es_graph_node_t>(nodes[3])
        };
        if (cc_major >= 9) {
            int32_t types[3] = { 0, 1, 0 };  // Default, Programmatic, Default
            REQUIRE(es_graph_add_deps_flushed(reinterpret_cast<es_graph_t>(g_mix), from_arr, to_arr, types, 3, &flushes) == ES_OK,
                    "mixed PDL add_deps_flushed failed");
            REQUIRE(flushes == 3, "mixed {0, 1, 0} batch must flush 3 times");
        } else {
            std::printf("  sm_%d: exercising default-only PDL graph edge fallback (programmatic edges need sm_90+)\n",
                        cc_major * 10 + cc_minor);
            int32_t types[3] = { 0, 0, 0 };  // Default-only on < sm_90
            REQUIRE(es_graph_add_deps_flushed(reinterpret_cast<es_graph_t>(g_mix), from_arr, to_arr, types, 3, &flushes) == ES_OK,
                    "default 3-edge add_deps_flushed failed");
            REQUIRE(flushes == 1, "default {0, 0, 0} batch must flush once");
        }

        // Verify exact edge annotations stored in graph.
        size_t num_edges = 0;
        CUDA_CHECK(cudaGraphGetEdges(g_mix, nullptr, nullptr, nullptr, &num_edges));
        REQUIRE(num_edges == 3, "graph must have 3 edges");
        std::vector<cudaGraphNode_t> e_from(num_edges), e_to(num_edges);
        std::vector<cudaGraphEdgeData> e_data(num_edges);
        CUDA_CHECK(cudaGraphGetEdges(g_mix, e_from.data(), e_to.data(), e_data.data(), &num_edges));

        int prog_count = 0;
        int def_count = 0;
        for (size_t i = 0; i < num_edges; ++i) {
            if (cc_major >= 9 && e_from[i] == nodes[1] && e_to[i] == nodes[2]) {
                REQUIRE(e_data[i].type == cudaGraphDependencyTypeProgrammatic,
                        "edge 1->2 must retain Programmatic annotation");
                ++prog_count;
            } else {
                REQUIRE(e_data[i].type == cudaGraphDependencyTypeDefault,
                        "non-PDL edges must retain Default annotation");
                ++def_count;
            }
        }
        if (cc_major >= 9) {
            REQUIRE(prog_count == 1 && def_count == 2, "expected 1 Programmatic and 2 Default edges");
        } else {
            REQUIRE(prog_count == 0 && def_count == 3, "expected 3 Default edges on < sm_90");
        }

        cudaGraphExec_t exec = nullptr;
        CUDA_CHECK(cudaGraphInstantiate(&exec, g_mix, 0));
        CUDA_CHECK(cudaMemset(d_buf, 0, kN * sizeof(float)));
        CUDA_CHECK(cudaGraphLaunch(exec, nullptr));
        CUDA_CHECK(cudaDeviceSynchronize());

        std::vector<float> h_out(kN);
        CUDA_CHECK(cudaMemcpy(h_out.data(), d_buf, kN * sizeof(float), cudaMemcpyDeviceToHost));
        for (int i = 0; i < kN; ++i) {
            REQUIRE(std::fabs(h_out[i] - 20.0f) < 1e-5f, "graph execution result mismatch");
        }
        CUDA_CHECK(cudaGraphExecDestroy(exec));
        CUDA_CHECK(cudaGraphDestroy(g_mix));
    }

    CUDA_CHECK(cudaFree(d_buf));
    if (cc_major >= 9) {
        std::printf("  PASS graph_pdl_flush: homogeneous flushes=1, mixed PDL flushes=3, live graph output=20.0 exact\n");
    } else {
        std::printf("  PASS graph_pdl_flush: homogeneous flushes=1, default 3-edge flushes=1 (PDL skipped on sm_%d), live graph output=20.0 exact\n",
                    cc_major * 10 + cc_minor);
    }
}

void test_gdn_lossless_codec() {
    std::printf("[gdn_lossless_codec] Testing es_gdn_state_lossless_encode_f32 / decode_f32...\n");

    constexpr int kNumMats = 4;
    constexpr int kDim = 128;
    constexpr int kElems = kDim * kDim;
    constexpr int kStride = 73728;

    // Negative controls.
    REQUIRE(es_gdn_state_lossless_encode_f32(nullptr, nullptr, nullptr, 1, kStride, nullptr) == ES_ERR_INVALID_ARG,
            "encode null ptr must fail");
    REQUIRE(es_gdn_state_lossless_encode_f32(reinterpret_cast<const float*>(1),
                                             reinterpret_cast<void*>(1), nullptr, 1, 1024, nullptr) == ES_ERR_INVALID_ARG,
            "encode small stride must fail");

    Xorshift32 rng(0xCAFEBABEu);
    std::vector<float> h_in(kNumMats * kElems, 0.0f);

    // Matrix 0: structured low-rank (rank 8) GDN state.
    {
        std::vector<float> U(kDim * 8), V(kDim * 8);
        for (float& x : U) x = rng.next_f32(-0.5f, 0.5f);
        for (float& x : V) x = rng.next_f32(-0.5f, 0.5f);
        for (int r = 0; r < kDim; ++r) {
            for (int c = 0; c < kDim; ++c) {
                float s = 0.0f;
                for (int k = 0; k < 8; ++k) s += U[r * 8 + k] * V[c * 8 + k];
                h_in[0 * kElems + r * kDim + c] = s;
            }
        }
    }

    // Matrix 1: structured low-rank (rank 16) GDN state.
    {
        std::vector<float> U(kDim * 16), V(kDim * 16);
        for (float& x : U) x = rng.next_f32(-0.4f, 0.4f);
        for (float& x : V) x = rng.next_f32(-0.4f, 0.4f);
        for (int r = 0; r < kDim; ++r) {
            for (int c = 0; c < kDim; ++c) {
                float s = 0.0f;
                for (int k = 0; k < 16; ++k) s += U[r * 16 + k] * V[c * 16 + k];
                h_in[1 * kElems + r * kDim + c] = s;
            }
        }
    }

    // Matrix 2: full-rank random FP32 state.
    for (int i = 0; i < kElems; ++i) {
        h_in[2 * kElems + i] = rng.next_f32(-10.0f, 10.0f);
    }

    // Matrix 3: edge-case IEEE-754 bit patterns (-0.0, +0.0, subnormals, extreme normals).
    {
        const uint32_t edge_bits[8] = {
            0x00000000u,  // +0.0
            0x80000000u,  // -0.0
            0x00000001u,  // smallest +subnormal
            0x80000001u,  // smallest -subnormal
            0x007FFFFFu,  // largest +subnormal
            0x807FFFFFu,  // largest -subnormal
            0x3F800000u,  // +1.0
            0xBF800000u,  // -1.0
        };
        for (int i = 0; i < kElems; ++i) {
            uint32_t bits = (i < 1024) ? edge_bits[i & 7] : (rng.next_u32() & 0x7F7FFFFFu);
            std::memcpy(&h_in[3 * kElems + i], &bits, sizeof(float));
        }
    }

    float* d_in = nullptr;
    float* d_out = nullptr;
    uint8_t* d_pkts = nullptr;
    uint32_t* d_sizes = nullptr;
    int32_t* d_status = nullptr;

    CUDA_CHECK(cudaMalloc(&d_in, kNumMats * kElems * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_out, kNumMats * kElems * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_pkts, kNumMats * kStride));
    CUDA_CHECK(cudaMalloc(&d_sizes, kNumMats * sizeof(uint32_t)));
    CUDA_CHECK(cudaMalloc(&d_status, kNumMats * sizeof(int32_t)));

    CUDA_CHECK(cudaMemcpy(d_in, h_in.data(), kNumMats * kElems * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemset(d_out, 0xA5, kNumMats * kElems * sizeof(float)));

    REQUIRE(es_gdn_state_lossless_encode_f32(d_in, d_pkts, d_sizes, kNumMats, kStride, nullptr) == ES_OK,
            "encode failed");
    REQUIRE(es_gdn_state_lossless_decode_f32(d_pkts, d_out, d_status, kNumMats, kStride, 1, nullptr) == ES_OK,
            "decode failed");

    std::vector<float> h_out(kNumMats * kElems);
    std::vector<uint32_t> h_sizes(kNumMats);
    std::vector<int32_t> h_status(kNumMats);
    CUDA_CHECK(cudaMemcpy(h_out.data(), d_out, kNumMats * kElems * sizeof(float), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(h_sizes.data(), d_sizes, kNumMats * sizeof(uint32_t), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(h_status.data(), d_status, kNumMats * sizeof(int32_t), cudaMemcpyDeviceToHost));

    for (int m = 0; m < kNumMats; ++m) {
        REQUIRE(h_status[m] == 0, "matrix decode status must be 0");
        int bit_diffs = 0;
        for (int i = 0; i < kElems; ++i) {
            uint32_t a = 0, b = 0;
            std::memcpy(&a, &h_in[m * kElems + i], sizeof(uint32_t));
            std::memcpy(&b, &h_out[m * kElems + i], sizeof(uint32_t));
            if (a != b) ++bit_diffs;
        }
        REQUIRE(bit_diffs == 0, "0-ULP bit-exact roundtrip failed");
    }

    double ratio_r8 = 65536.0 / static_cast<double>(h_sizes[0]);
    double ratio_r16 = 65536.0 / static_cast<double>(h_sizes[1]);
    double ratio_rand = 65536.0 / static_cast<double>(h_sizes[2]);
    double ratio_edge = 65536.0 / static_cast<double>(h_sizes[3]);
    REQUIRE(ratio_r8 > 1.1, "rank-8 compression ratio must exceed 1.1x");
    REQUIRE(ratio_r16 > 1.1, "rank-16 compression ratio must exceed 1.1x");

    // Sabotage arm 1: flip 1 bit in compressed payload of matrix 0.
    uint8_t byte_orig = 0;
    CUDA_CHECK(cudaMemcpy(&byte_orig, d_pkts + 800 + 17, 1, cudaMemcpyDeviceToHost));
    uint8_t byte_flipped = byte_orig ^ 0x04u;
    CUDA_CHECK(cudaMemcpy(d_pkts + 800 + 17, &byte_flipped, 1, cudaMemcpyHostToDevice));

    es_status_t sab_st1 = es_gdn_state_lossless_decode_f32(
        d_pkts, d_out, d_status, kNumMats, kStride, 1, nullptr);
    CUDA_CHECK(cudaMemcpy(h_status.data(), d_status, kNumMats * sizeof(int32_t), cudaMemcpyDeviceToHost));
    REQUIRE(sab_st1 != ES_OK && h_status[0] == 1,
            "1-bit payload flip must be caught by GF(2) CRC32");

    // Restore payload bit, flip 1 bit in header of matrix 1.
    CUDA_CHECK(cudaMemcpy(d_pkts + 800 + 17, &byte_orig, 1, cudaMemcpyHostToDevice));
    uint8_t hbyte_orig = 0;
    CUDA_CHECK(cudaMemcpy(&hbyte_orig, d_pkts + kStride + 40, 1, cudaMemcpyDeviceToHost));
    uint8_t hbyte_flipped = hbyte_orig ^ 0x01u;
    CUDA_CHECK(cudaMemcpy(d_pkts + kStride + 40, &hbyte_flipped, 1, cudaMemcpyHostToDevice));

    es_status_t sab_st2 = es_gdn_state_lossless_decode_f32(
        d_pkts, d_out, d_status, kNumMats, kStride, 1, nullptr);
    CUDA_CHECK(cudaMemcpy(h_status.data(), d_status, kNumMats * sizeof(int32_t), cudaMemcpyDeviceToHost));
    REQUIRE(sab_st2 != ES_OK && h_status[1] == 1,
            "1-bit header flip must be caught by GF(2) CRC32");

    CUDA_CHECK(cudaFree(d_in));
    CUDA_CHECK(cudaFree(d_out));
    CUDA_CHECK(cudaFree(d_pkts));
    CUDA_CHECK(cudaFree(d_sizes));
    CUDA_CHECK(cudaFree(d_status));

    std::printf("  PASS gdn_lossless_codec: 0-ULP exact on all 4 matrices (rank8=%u B [%.2fx], rank16=%u B [%.2fx], rand=%u B [%.2fx], edge=%u B [%.2fx]); 1-bit payload & header flips caught\n",
                h_sizes[0], ratio_r8, h_sizes[1], ratio_r16, h_sizes[2], ratio_rand, h_sizes[3], ratio_edge);
}

void cpu_ref_verify_attn(
    const std::vector<half>& q,
    const std::vector<half>& k_pre,
    const std::vector<half>& v_pre,
    const std::vector<half>& k_ver,
    const std::vector<half>& v_ver,
    const std::vector<uint64_t>* tree_mask,
    int bsz, int L, int prefix_len, int num_q_heads, int num_kv_heads, int head_dim,
    float sm_scale,
    std::vector<double>& ref_out,
    std::vector<double>& ref_lse)
{
    int G = num_q_heads / num_kv_heads;
    ref_out.assign(static_cast<size_t>(bsz) * L * num_q_heads * head_dim, 0.0);
    ref_lse.assign(static_cast<size_t>(bsz) * L * num_q_heads, -INFINITY);

    for (int b = 0; b < bsz; ++b) {
        for (int l = 0; l < L; ++l) {
            uint64_t mask = tree_mask ? (*tree_mask)[b * L + l] : ((1ULL << (l + 1)) - 1ULL);
            for (int qh = 0; qh < num_q_heads; ++qh) {
                int kv_h = qh / G;
                const half* q_ptr = &q[((b * L + l) * num_q_heads + qh) * head_dim];

                std::vector<double> scores;
                scores.reserve(prefix_len + L);
                double max_s = -INFINITY;

                for (int p = 0; p < prefix_len; ++p) {
                    const half* k_ptr = &k_pre[((b * prefix_len + p) * num_kv_heads + kv_h) * head_dim];
                    double dot = 0.0;
                    for (int d = 0; d < head_dim; ++d) {
                        dot += static_cast<double>(__half2float(q_ptr[d])) *
                               static_cast<double>(__half2float(k_ptr[d]));
                    }
                    double s = dot * static_cast<double>(sm_scale);
                    scores.push_back(s);
                    if (s > max_s) max_s = s;
                }
                for (int j = 0; j < L; ++j) {
                    if (((mask >> j) & 1ULL) == 0ULL) {
                        scores.push_back(-INFINITY);
                        continue;
                    }
                    const half* k_ptr = &k_ver[((b * L + j) * num_kv_heads + kv_h) * head_dim];
                    double dot = 0.0;
                    for (int d = 0; d < head_dim; ++d) {
                        dot += static_cast<double>(__half2float(q_ptr[d])) *
                               static_cast<double>(__half2float(k_ptr[d]));
                    }
                    double s = dot * static_cast<double>(sm_scale);
                    scores.push_back(s);
                    if (s > max_s) max_s = s;
                }

                double denom = 0.0;
                for (double s : scores) {
                    if (s > -INFINITY) denom += std::exp(s - max_s);
                }
                ref_lse[(b * L + l) * num_q_heads + qh] = max_s + std::log(denom);

                double* o_ptr = &ref_out[((b * L + l) * num_q_heads + qh) * head_dim];
                for (int d = 0; d < head_dim; ++d) {
                    double acc = 0.0;
                    for (int p = 0; p < prefix_len; ++p) {
                        double w = std::exp(scores[p] - max_s) / denom;
                        const half* v_ptr = &v_pre[((b * prefix_len + p) * num_kv_heads + kv_h) * head_dim];
                        acc += w * static_cast<double>(__half2float(v_ptr[d]));
                    }
                    for (int j = 0; j < L; ++j) {
                        double s = scores[prefix_len + j];
                        if (s == -INFINITY) continue;
                        double w = std::exp(s - max_s) / denom;
                        const half* v_ptr = &v_ver[((b * L + j) * num_kv_heads + kv_h) * head_dim];
                        acc += w * static_cast<double>(__half2float(v_ptr[d]));
                    }
                    o_ptr[d] = acc;
                }
            }
        }
    }
}

void test_splitkv_verify() {
    std::printf("[splitkv_verify] Testing es_kv_gqa_splitkv_verify_f16...\n");

    // Negative control.
    REQUIRE(es_kv_gqa_splitkv_verify_f16(nullptr, nullptr, nullptr, nullptr, nullptr, nullptr,
                                         nullptr, nullptr, nullptr, nullptr,
                                         1, 8, 64, 16, 4, 64, 4, 0.125f, nullptr) == ES_ERR_INVALID_ARG,
            "null args must return ES_ERR_INVALID_ARG");

    Xorshift32 rng(0x13579BDFu);
    auto run_case = [&](const char* label, int bsz, int L, int prefix_len,
                        int num_q_heads, int num_kv_heads, int head_dim,
                        int num_prefix_splits, const std::vector<uint64_t>* tree_mask,
                        bool test_sabotage) {
        float sm_scale = 1.0f / std::sqrt(static_cast<float>(head_dim));
        std::vector<half> h_q(bsz * L * num_q_heads * head_dim);
        std::vector<half> h_kpre(bsz * prefix_len * num_kv_heads * head_dim);
        std::vector<half> h_vpre(bsz * prefix_len * num_kv_heads * head_dim);
        std::vector<half> h_kver(bsz * L * num_kv_heads * head_dim);
        std::vector<half> h_vver(bsz * L * num_kv_heads * head_dim);
        for (half& x : h_q) x = __float2half_rn(rng.next_f32(-0.8f, 0.8f));
        for (half& x : h_kpre) x = __float2half_rn(rng.next_f32(-0.8f, 0.8f));
        for (half& x : h_vpre) x = __float2half_rn(rng.next_f32(-0.8f, 0.8f));
        for (half& x : h_kver) x = __float2half_rn(rng.next_f32(-0.8f, 0.8f));
        for (half& x : h_vver) x = __float2half_rn(rng.next_f32(-0.8f, 0.8f));

        std::vector<double> ref_out, ref_lse;
        cpu_ref_verify_attn(h_q, h_kpre, h_vpre, h_kver, h_vver, tree_mask,
                            bsz, L, prefix_len, num_q_heads, num_kv_heads, head_dim,
                            sm_scale, ref_out, ref_lse);

        int total_splits = num_prefix_splits + 1;
        half *d_q = nullptr, *d_kpre = nullptr, *d_vpre = nullptr, *d_kver = nullptr, *d_vver = nullptr, *d_out = nullptr;
        float *d_split_out = nullptr, *d_split_lse = nullptr, *d_out_lse = nullptr;
        uint64_t* d_mask = nullptr;

        CUDA_CHECK(cudaMalloc(&d_q, h_q.size() * sizeof(half)));
        CUDA_CHECK(cudaMalloc(&d_kpre, h_kpre.size() * sizeof(half)));
        CUDA_CHECK(cudaMalloc(&d_vpre, h_vpre.size() * sizeof(half)));
        CUDA_CHECK(cudaMalloc(&d_kver, h_kver.size() * sizeof(half)));
        CUDA_CHECK(cudaMalloc(&d_vver, h_vver.size() * sizeof(half)));
        CUDA_CHECK(cudaMalloc(&d_out, h_q.size() * sizeof(half)));
        CUDA_CHECK(cudaMalloc(&d_split_out, static_cast<size_t>(total_splits) * h_q.size() * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_split_lse, static_cast<size_t>(total_splits) * bsz * L * num_q_heads * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_out_lse, static_cast<size_t>(bsz) * L * num_q_heads * sizeof(float)));
        if (tree_mask) {
            CUDA_CHECK(cudaMalloc(&d_mask, tree_mask->size() * sizeof(uint64_t)));
            CUDA_CHECK(cudaMemcpy(d_mask, tree_mask->data(), tree_mask->size() * sizeof(uint64_t), cudaMemcpyHostToDevice));
        }

        CUDA_CHECK(cudaMemcpy(d_q, h_q.data(), h_q.size() * sizeof(half), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_kpre, h_kpre.data(), h_kpre.size() * sizeof(half), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_vpre, h_vpre.data(), h_vpre.size() * sizeof(half), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_kver, h_kver.data(), h_kver.size() * sizeof(half), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_vver, h_vver.data(), h_vver.size() * sizeof(half), cudaMemcpyHostToDevice));

        // Law 33 NaN poison + D2H readback verification on outputs before launch.
        const uint16_t kPoisonNanF16 = 0x7E12u;
        const uint32_t kPoisonNanF32 = 0x7FC01234u;
        std::vector<uint16_t> poison_out(h_q.size(), kPoisonNanF16);
        std::vector<uint32_t> poison_lse(static_cast<size_t>(bsz) * L * num_q_heads, kPoisonNanF32);
        CUDA_CHECK(cudaMemcpy(d_out, poison_out.data(), poison_out.size() * sizeof(uint16_t), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_out_lse, poison_lse.data(), poison_lse.size() * sizeof(uint32_t), cudaMemcpyHostToDevice));
        std::vector<uint16_t> rb_out(poison_out.size(), 0);
        std::vector<uint32_t> rb_lse(poison_lse.size(), 0);
        CUDA_CHECK(cudaMemcpy(rb_out.data(), d_out, rb_out.size() * sizeof(uint16_t), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(rb_lse.data(), d_out_lse, rb_lse.size() * sizeof(uint32_t), cudaMemcpyDeviceToHost));
        REQUIRE(std::memcmp(rb_out.data(), poison_out.data(), rb_out.size() * sizeof(uint16_t)) == 0 &&
                std::memcmp(rb_lse.data(), poison_lse.data(), rb_lse.size() * sizeof(uint32_t)) == 0,
                "NaN poison readback failed to land on splitkv output buffers");

        REQUIRE(es_kv_gqa_splitkv_verify_f16(
                    d_q, d_kpre, d_vpre, d_kver, d_vver, d_mask,
                    d_split_out, d_split_lse, d_out, d_out_lse,
                    bsz, L, prefix_len, num_q_heads, num_kv_heads, head_dim,
                    num_prefix_splits, sm_scale, nullptr) == ES_OK,
                "es_kv_gqa_splitkv_verify_f16 failed");
        CUDA_CHECK(cudaDeviceSynchronize());

        std::vector<half> h_out(h_q.size());
        std::vector<float> h_lse(bsz * L * num_q_heads);
        CUDA_CHECK(cudaMemcpy(h_out.data(), d_out, h_out.size() * sizeof(half), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(h_lse.data(), d_out_lse, h_lse.size() * sizeof(float), cudaMemcpyDeviceToHost));
        for (size_t i = 0; i < h_out.size(); ++i) {
            REQUIRE(std::isfinite(static_cast<double>(__half2float(h_out[i]))),
                    "splitkv output contains non-finite value (NaN poison survived)");
        }
        for (size_t i = 0; i < h_lse.size(); ++i) {
            REQUIRE(std::isfinite(static_cast<double>(h_lse[i])),
                    "splitkv LSE contains non-finite value (NaN poison survived)");
        }

        // CUDA-event roofline measurement for es_kv_gqa_splitkv_verify_f16.
        cudaEvent_t ev0 = nullptr, ev1 = nullptr;
        CUDA_CHECK(cudaEventCreate(&ev0));
        CUDA_CHECK(cudaEventCreate(&ev1));
        for (int w = 0; w < 3; ++w) {
            REQUIRE(es_kv_gqa_splitkv_verify_f16(
                        d_q, d_kpre, d_vpre, d_kver, d_vver, d_mask,
                        d_split_out, d_split_lse, d_out, d_out_lse,
                        bsz, L, prefix_len, num_q_heads, num_kv_heads, head_dim,
                        num_prefix_splits, sm_scale, nullptr) == ES_OK,
                    "splitkv warmup launch failed");
        }
        constexpr int kRoofIters = 15;
        CUDA_CHECK(cudaEventRecord(ev0, nullptr));
        for (int it = 0; it < kRoofIters; ++it) {
            REQUIRE(es_kv_gqa_splitkv_verify_f16(
                        d_q, d_kpre, d_vpre, d_kver, d_vver, d_mask,
                        d_split_out, d_split_lse, d_out, d_out_lse,
                        bsz, L, prefix_len, num_q_heads, num_kv_heads, head_dim,
                        num_prefix_splits, sm_scale, nullptr) == ES_OK,
                    "splitkv roofline launch failed");
        }
        CUDA_CHECK(cudaEventRecord(ev1, nullptr));
        CUDA_CHECK(cudaEventSynchronize(ev1));
        float ms_total = 0.0f;
        CUDA_CHECK(cudaEventElapsedTime(&ms_total, ev0, ev1));
        CUDA_CHECK(cudaEventDestroy(ev0));
        CUDA_CHECK(cudaEventDestroy(ev1));
        const double bytes_moved = static_cast<double>(
            (h_q.size() * 2u + h_kpre.size() + h_vpre.size() + h_kver.size() + h_vver.size()) * sizeof(half) +
            h_lse.size() * sizeof(float));
        const double ms_avg = static_cast<double>(ms_total) / static_cast<double>(kRoofIters);
        const double gbps = (ms_avg > 0.0) ? ((bytes_moved / 1e9) / (ms_avg / 1e3)) : 0.0;
        std::printf("  [roofline] splitkv_verify [%s]: bytes_moved=%.0f  %.4f ms  %.1f GB/s  %.1f%% HBM roof\n",
                    label, bytes_moved, ms_avg, gbps, 100.0 * gbps / 1800.0);

        double max_err = 0.0;
        for (size_t i = 0; i < h_out.size(); ++i) {
            double e = std::fabs(static_cast<double>(__half2float(h_out[i])) - ref_out[i]);
            if (e > max_err) max_err = e;
        }
        double max_lse_err = 0.0;
        for (size_t i = 0; i < h_lse.size(); ++i) {
            double e = std::fabs(static_cast<double>(h_lse[i]) - ref_lse[i]);
            if (e > max_lse_err) max_lse_err = e;
        }
        REQUIRE(max_err < 2e-3, "Split-KV verify output max_err exceeded 2e-3");
        REQUIRE(max_lse_err < 2e-3, "Split-KV verify LSE max_err exceeded 2e-3");

        if (test_sabotage) {
            // Sabotage arm: run with NULL (causal) mask against branching tree reference.
            REQUIRE(es_kv_gqa_splitkv_verify_f16(
                        d_q, d_kpre, d_vpre, d_kver, d_vver, nullptr,
                        d_split_out, d_split_lse, d_out, d_out_lse,
                        bsz, L, prefix_len, num_q_heads, num_kv_heads, head_dim,
                        num_prefix_splits, sm_scale, nullptr) == ES_OK,
                    "sabotage run launch failed");
            CUDA_CHECK(cudaDeviceSynchronize());
            CUDA_CHECK(cudaMemcpy(h_out.data(), d_out, h_out.size() * sizeof(half), cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaMemcpy(h_lse.data(), d_out_lse, h_lse.size() * sizeof(float), cudaMemcpyDeviceToHost));
            double sab_err = 0.0;
            for (size_t i = 0; i < h_out.size(); ++i) {
                double e = std::fabs(static_cast<double>(__half2float(h_out[i])) - ref_out[i]);
                if (e > sab_err) sab_err = e;
            }
            double sab_lse_err = 0.0;
            for (size_t i = 0; i < h_lse.size(); ++i) {
                double e = std::fabs(static_cast<double>(h_lse[i]) - ref_lse[i]);
                if (e > sab_lse_err) sab_lse_err = e;
            }
            REQUIRE(sab_err > 2e-3 || sab_lse_err > 2e-3,
                    "sabotage arm: wrong mask must fail error fence");
            std::printf("  PASS splitkv_verify [%s]: max_err=%.6f, max_lse_err=%.6f (sabotage wrong-mask err=%.6f, lse_err=%.6f caught)\n",
                        label, max_err, max_lse_err, sab_err, sab_lse_err);
        } else {
            std::printf("  PASS splitkv_verify [%s]: max_err=%.6f, max_lse_err=%.6f\n",
                        label, max_err, max_lse_err);
        }

        CUDA_CHECK(cudaFree(d_q));
        CUDA_CHECK(cudaFree(d_kpre));
        CUDA_CHECK(cudaFree(d_vpre));
        CUDA_CHECK(cudaFree(d_kver));
        CUDA_CHECK(cudaFree(d_vver));
        CUDA_CHECK(cudaFree(d_out));
        CUDA_CHECK(cudaFree(d_split_out));
        CUDA_CHECK(cudaFree(d_split_lse));
        CUDA_CHECK(cudaFree(d_out_lse));
        if (d_mask) CUDA_CHECK(cudaFree(d_mask));
    };

    // Case A: Causal mask, L=8, G=4 (16 Q / 4 KV), prefix_len=64, 4 prefix splits (+1 verify split).
    run_case("causal L=8 G=4 S=4", 1, 8, 64, 16, 4, 64, 4, nullptr, false);

    // Case B: Non-linear branching tree mask, L=8, G=4, prefix_len=53, 3 prefix splits (+1 verify split).
    std::vector<uint64_t> tree_mask = {
        0x01ULL,  // 0: root
        0x03ULL,  // 1: {0, 1}
        0x05ULL,  // 2: {0, 2} (sibling of 1)
        0x0BULL,  // 3: {0, 1, 3}
        0x13ULL,  // 4: {0, 1, 4}
        0x25ULL,  // 5: {0, 2, 5}
        0x4BULL,  // 6: {0, 1, 3, 6}
        0xA5ULL,  // 7: {0, 2, 5, 7}
    };
    run_case("tree L=8 G=4 S=3", 1, 8, 53, 16, 4, 64, 3, &tree_mask, true);
}

}  // namespace

int main(int argc, char** argv) {
    (void)argc;
    (void)argv;
    test_green_ctx_trio();
    test_graph_pdl_flush();
    test_gdn_lossless_codec();
    test_splitkv_verify();
    std::printf("ALL GDN CODEC + SPLIT-KV VERIFY PROOFS PASSED\n");
    return 0;
}
