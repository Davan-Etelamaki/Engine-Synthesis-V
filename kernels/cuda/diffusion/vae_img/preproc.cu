// Structural conditioning image preprocessor CUDA kernels on interleaved RGB
// uint8 [h, w, 3]: edge-detector (Gaussian+Sobel+NMS+hysteresis), scribble
// (Sobel+threshold+dilate), soft-edge/line-art (Scharr/DoG), and tile box blur.
// Zero mutable device globals; caller owns any scratch; explicit stream handle.

#include "es_kernels/diffusion.h"

#include <cuda_runtime.h>
#include <math.h>
#include <stdint.h>

namespace {

__device__ __forceinline__ int32_t clamp_i32(int32_t v, int32_t lo, int32_t hi) {
    return (v < lo) ? lo : ((v > hi) ? hi : v);
}

__device__ __forceinline__ float rgb_to_gray(const uint8_t* rgb_in, int32_t h, int32_t w, int32_t y, int32_t x) {
    const int32_t cy = clamp_i32(y, 0, h - 1);
    const int32_t cx = clamp_i32(x, 0, w - 1);
    const int64_t off = (static_cast<int64_t>(cy) * w + cx) * 3;
    return 0.2126f * static_cast<float>(rgb_in[off + 0]) +
           0.7152f * static_cast<float>(rgb_in[off + 1]) +
           0.0722f * static_cast<float>(rgb_in[off + 2]);
}

__device__ __forceinline__ float binom5_weight(int32_t d) {
    switch (d) {
        case -2: return 1.0f;
        case -1: return 4.0f;
        case 0:  return 6.0f;
        case 1:  return 4.0f;
        case 2:  return 1.0f;
        default: return 0.0f;
    }
}

__device__ __forceinline__ float binom3_weight(int32_t d) {
    return (d == 0) ? 2.0f : 1.0f;
}

__device__ __forceinline__ uint8_t float_to_u8_clamped(float v) {
    if (v <= 0.0f) return 0u;
    if (v >= 255.0f) return 255u;
    return static_cast<uint8_t>(rintf(v));
}

__global__ __launch_bounds__(256) void preproc_canny_gauss_kernel(
    const uint8_t* __restrict__ rgb_in,
    float* __restrict__ blur_out,
    int32_t h,
    int32_t w)
{
    // Separable 2x 1D 5-tap binomial Gaussian ([1, 4, 6, 4, 1]) in SMEM.
    // Loads 20x20 grayscale halo tile once -> horizontal 1D -> vertical 1D.
    constexpr int TILE = 16;
    constexpr int HALO = 2;
    constexpr int SM_W = TILE + 2 * HALO;  // 20
    __shared__ float sh_gray[SM_W][SM_W];
    __shared__ float sh_horiz[SM_W][TILE];

    const int tx = threadIdx.x;
    const int ty = threadIdx.y;
    const int tid = ty * TILE + tx;
    const int x0 = static_cast<int32_t>(blockIdx.x) * TILE - HALO;
    const int y0 = static_cast<int32_t>(blockIdx.y) * TILE - HALO;

    for (int idx = tid; idx < SM_W * SM_W; idx += TILE * TILE) {
        const int sy = idx / SM_W;
        const int sx = idx - sy * SM_W;
        sh_gray[sy][sx] = rgb_to_gray(rgb_in, h, w, y0 + sy, x0 + sx);
    }
    __syncthreads();

    for (int idx = tid; idx < SM_W * TILE; idx += TILE * TILE) {
        const int sy = idx / TILE;
        const int sx = idx - sy * TILE;
        const float v = sh_gray[sy][sx + 0]
                      + 4.0f * sh_gray[sy][sx + 1]
                      + 6.0f * sh_gray[sy][sx + 2]
                      + 4.0f * sh_gray[sy][sx + 3]
                      + sh_gray[sy][sx + 4];
        sh_horiz[sy][sx] = v;
    }
    __syncthreads();

    const int32_t x = static_cast<int32_t>(blockIdx.x) * TILE + tx;
    const int32_t y = static_cast<int32_t>(blockIdx.y) * TILE + ty;
    if (x < w && y < h) {
        const float sum = sh_horiz[ty + 0][tx]
                        + 4.0f * sh_horiz[ty + 1][tx]
                        + 6.0f * sh_horiz[ty + 2][tx]
                        + 4.0f * sh_horiz[ty + 3][tx]
                        + sh_horiz[ty + 4][tx];
        blur_out[static_cast<int64_t>(y) * w + x] = (sum * (1.0f / 256.0f)) / 255.0f;
    }
}

__global__ __launch_bounds__(256) void preproc_canny_sobel_kernel(
    const float* __restrict__ blur_in,
    float* __restrict__ mag_out,
    float* __restrict__ dir_out,
    int32_t h,
    int32_t w)
{
    // 18x18 SMEM halo tile with clamp-to-edge eliminates redundant 3x3 global reads.
    constexpr int TILE = 16;
    constexpr int SM_W = TILE + 2;  // 18
    __shared__ float sh[SM_W][SM_W];

    const int tx = threadIdx.x;
    const int ty = threadIdx.y;
    const int tid = ty * TILE + tx;
    const int32_t x0 = static_cast<int32_t>(blockIdx.x) * TILE - 1;
    const int32_t y0 = static_cast<int32_t>(blockIdx.y) * TILE - 1;

    for (int idx = tid; idx < SM_W * SM_W; idx += TILE * TILE) {
        const int sy = idx / SM_W;
        const int sx = idx - sy * SM_W;
        const int32_t gy = clamp_i32(y0 + sy, 0, h - 1);
        const int32_t gx = clamp_i32(x0 + sx, 0, w - 1);
        sh[sy][sx] = blur_in[static_cast<int64_t>(gy) * w + gx];
    }
    __syncthreads();

    const int32_t x = static_cast<int32_t>(blockIdx.x) * TILE + tx;
    const int32_t y = static_cast<int32_t>(blockIdx.y) * TILE + ty;
    if (x >= w || y >= h) return;

    const float p00 = sh[ty + 0][tx + 0];
    const float p01 = sh[ty + 0][tx + 1];
    const float p02 = sh[ty + 0][tx + 2];
    const float p10 = sh[ty + 1][tx + 0];
    const float p12 = sh[ty + 1][tx + 2];
    const float p20 = sh[ty + 2][tx + 0];
    const float p21 = sh[ty + 2][tx + 1];
    const float p22 = sh[ty + 2][tx + 2];

    const float gx = -p00 + p02 - 2.0f * p10 + 2.0f * p12 - p20 + p22;
    const float gy = -p00 - 2.0f * p01 - p02 + p20 + 2.0f * p21 + p22;
    const float mag = sqrtf(fmaf(gx, gx, gy * gy));

    // Branch/ratio-free octant NMS using tan(22.5 deg) = sqrt(2)-1 and tan(67.5 deg) = sqrt(2)+1.
    constexpr float kTan225 = 0.4142135623730950488f;
    constexpr float kTan675 = 2.4142135623730950488f;
    const float agx = fabsf(gx);
    const float agy = fabsf(gy);
    const bool same_sign = ((gx > 0.0f) == (gy > 0.0f)) || (gx == 0.0f) || (gy == 0.0f);

    float d = 0.0f;
    if (agx == 0.0f && agy == 0.0f) {
        d = 0.0f;
    } else if (same_sign) {
        if (agy >= kTan675 * agx) {
            d = 2.0f;
        } else if (agy >= kTan225 * agx) {
            d = 1.0f;
        }
    } else {
        if (agy > kTan675 * agx) {
            d = 2.0f;
        } else if (agy > kTan225 * agx) {
            d = 3.0f;
        }
    }

    const int64_t idx = static_cast<int64_t>(y) * w + x;
    mag_out[idx] = mag;
    dir_out[idx] = d;
}

__global__ void preproc_canny_nms_kernel(
    const float* __restrict__ mag_in,
    const float* __restrict__ dir_in,
    uint8_t* __restrict__ rgb_out,
    int32_t h,
    int32_t w,
    float low_thresh,
    float high_thresh)
{
    const int32_t x = static_cast<int32_t>(blockIdx.x * blockDim.x + threadIdx.x);
    const int32_t y = static_cast<int32_t>(blockIdx.y * blockDim.y + threadIdx.y);
    if (x >= w || y >= h) return;

    const int64_t idx = static_cast<int64_t>(y) * w + x;
    const float m = mag_in[idx];
    const int32_t d = static_cast<int32_t>(dir_in[idx]);

    int32_t dx = 0;
    int32_t dy = 0;
    if (d == 0) {
        dx = 1; dy = 0;
    } else if (d == 1) {
        dx = 1; dy = 1;
    } else if (d == 2) {
        dx = 0; dy = 1;
    } else {
        dx = -1; dy = 1;
    }

    float n1 = 0.0f;
    float n2 = 0.0f;
    const int32_t x1 = x + dx;
    const int32_t y1 = y + dy;
    const int32_t x2 = x - dx;
    const int32_t y2 = y - dy;
    if (x1 >= 0 && x1 < w && y1 >= 0 && y1 < h) {
        n1 = mag_in[static_cast<int64_t>(y1) * w + x1];
    }
    if (x2 >= 0 && x2 < w && y2 >= 0 && y2 < h) {
        n2 = mag_in[static_cast<int64_t>(y2) * w + x2];
    }

    uint8_t state = 0u;
    if (m >= n1 && m >= n2) {
        if (m >= high_thresh) {
            state = 255u;
        } else if (m >= low_thresh) {
            state = 128u;
        }
    }
    rgb_out[idx * 3 + 0] = state;
    rgb_out[idx * 3 + 1] = 0u;
    rgb_out[idx * 3 + 2] = 0u;
}

__global__ __launch_bounds__(256) void preproc_canny_hysteresis_pass_kernel(
    uint8_t* __restrict__ rgb_out,
    int32_t h,
    int32_t w,
    int32_t src_ch,
    int32_t dst_ch)
{
    // 18x18 SMEM halo tile eliminates redundant 8-neighbor global reads.
    constexpr int TILE = 16;
    constexpr int SM_W = TILE + 2;
    __shared__ uint8_t sh[SM_W][SM_W];

    const int tx = threadIdx.x;
    const int ty = threadIdx.y;
    const int tid = ty * TILE + tx;
    const int32_t x0 = static_cast<int32_t>(blockIdx.x) * TILE - 1;
    const int32_t y0 = static_cast<int32_t>(blockIdx.y) * TILE - 1;

    for (int idx = tid; idx < SM_W * SM_W; idx += TILE * TILE) {
        const int sy = idx / SM_W;
        const int sx = idx - sy * SM_W;
        const int32_t gy = y0 + sy;
        const int32_t gx = x0 + sx;
        sh[sy][sx] = (gy >= 0 && gy < h && gx >= 0 && gx < w)
            ? rgb_out[(static_cast<int64_t>(gy) * w + gx) * 3 + src_ch]
            : 0u;
    }
    __syncthreads();

    const int32_t x = static_cast<int32_t>(blockIdx.x) * TILE + tx;
    const int32_t y = static_cast<int32_t>(blockIdx.y) * TILE + ty;
    if (x >= w || y >= h) return;

    uint8_t cur = sh[ty + 1][tx + 1];
    if (cur == 128u) {
        const bool strong =
            (sh[ty + 0][tx + 0] == 255u) || (sh[ty + 0][tx + 1] == 255u) || (sh[ty + 0][tx + 2] == 255u) ||
            (sh[ty + 1][tx + 0] == 255u) ||                                 (sh[ty + 1][tx + 2] == 255u) ||
            (sh[ty + 2][tx + 0] == 255u) || (sh[ty + 2][tx + 1] == 255u) || (sh[ty + 2][tx + 2] == 255u);
        if (strong) cur = 255u;
    }
    rgb_out[(static_cast<int64_t>(y) * w + x) * 3 + dst_ch] = cur;
}

__global__ void preproc_canny_finalize_kernel(
    uint8_t* __restrict__ rgb_out,
    int32_t h,
    int32_t w)
{
    const int32_t x = static_cast<int32_t>(blockIdx.x * blockDim.x + threadIdx.x);
    const int32_t y = static_cast<int32_t>(blockIdx.y * blockDim.y + threadIdx.y);
    if (x >= w || y >= h) return;

    const int64_t off = (static_cast<int64_t>(y) * w + x) * 3;
    const uint8_t v = (rgb_out[off + 0] == 255u) ? 255u : 0u;
    rgb_out[off + 0] = v;
    rgb_out[off + 1] = v;
    rgb_out[off + 2] = v;
}

__global__ void preproc_scribble_edge_kernel(
    const uint8_t* __restrict__ rgb_in,
    uint8_t* __restrict__ rgb_out,
    int32_t h,
    int32_t w,
    int32_t invert,
    int32_t direct_rgb,
    uint8_t threshold)
{
    const int32_t x = static_cast<int32_t>(blockIdx.x * blockDim.x + threadIdx.x);
    const int32_t y = static_cast<int32_t>(blockIdx.y * blockDim.y + threadIdx.y);
    if (x >= w || y >= h) return;

    const float p00 = rgb_to_gray(rgb_in, h, w, y - 1, x - 1);
    const float p01 = rgb_to_gray(rgb_in, h, w, y - 1, x);
    const float p02 = rgb_to_gray(rgb_in, h, w, y - 1, x + 1);
    const float p10 = rgb_to_gray(rgb_in, h, w, y, x - 1);
    const float p12 = rgb_to_gray(rgb_in, h, w, y, x + 1);
    const float p20 = rgb_to_gray(rgb_in, h, w, y + 1, x - 1);
    const float p21 = rgb_to_gray(rgb_in, h, w, y + 1, x);
    const float p22 = rgb_to_gray(rgb_in, h, w, y + 1, x + 1);

    const float gx = -p00 + p02 - 2.0f * p10 + 2.0f * p12 - p20 + p22;
    const float gy = -p00 - 2.0f * p01 - p02 + p20 + 2.0f * p21 + p22;
    const float mag = sqrtf(fmaf(gx, gx, gy * gy));
    uint8_t edge = (mag >= static_cast<float>(threshold)) ? 255u : 0u;
    const int64_t off = (static_cast<int64_t>(y) * w + x) * 3;
    if (direct_rgb) {
        if (invert) edge = static_cast<uint8_t>(255u - edge);
        rgb_out[off + 0] = edge;
        rgb_out[off + 1] = edge;
        rgb_out[off + 2] = edge;
    } else {
        rgb_out[off + 0] = edge;
        rgb_out[off + 1] = 0u;
        rgb_out[off + 2] = 0u;
    }
}

__global__ __launch_bounds__(256) void preproc_scribble_dilate_r1_kernel(
    uint8_t* __restrict__ rgb_out,
    int32_t h,
    int32_t w)
{
    constexpr int TILE = 16;
    constexpr int SM_W = TILE + 2;
    __shared__ uint8_t sh[SM_W][SM_W];

    const int tx = threadIdx.x;
    const int ty = threadIdx.y;
    const int tid = ty * TILE + tx;
    const int32_t x0 = static_cast<int32_t>(blockIdx.x) * TILE - 1;
    const int32_t y0 = static_cast<int32_t>(blockIdx.y) * TILE - 1;

    for (int idx = tid; idx < SM_W * SM_W; idx += TILE * TILE) {
        const int sy = idx / SM_W;
        const int sx = idx - sy * SM_W;
        const int32_t gy = y0 + sy;
        const int32_t gx = x0 + sx;
        sh[sy][sx] = (gy >= 0 && gy < h && gx >= 0 && gx < w)
            ? rgb_out[(static_cast<int64_t>(gy) * w + gx) * 3 + 0]
            : 0u;
    }
    __syncthreads();

    const int32_t x = static_cast<int32_t>(blockIdx.x) * TILE + tx;
    const int32_t y = static_cast<int32_t>(blockIdx.y) * TILE + ty;
    if (x >= w || y >= h) return;

    const bool hit =
        (sh[ty + 0][tx + 0] == 255u) || (sh[ty + 0][tx + 1] == 255u) || (sh[ty + 0][tx + 2] == 255u) ||
        (sh[ty + 1][tx + 0] == 255u) || (sh[ty + 1][tx + 1] == 255u) || (sh[ty + 1][tx + 2] == 255u) ||
        (sh[ty + 2][tx + 0] == 255u) || (sh[ty + 2][tx + 1] == 255u) || (sh[ty + 2][tx + 2] == 255u);
    rgb_out[(static_cast<int64_t>(y) * w + x) * 3 + 1] = hit ? 255u : 0u;
}

__global__ __launch_bounds__(256) void preproc_scribble_dilate_kernel(
    uint8_t* __restrict__ rgb_out,
    int32_t h,
    int32_t w,
    int32_t radius)
{
    // Halo tile up to radius 16: (16 + 32) x (16 + 32) = 2304 B uint8 SMEM.
    constexpr int TILE = 16;
    constexpr int MAX_SM = TILE + 32;
    __shared__ uint8_t sh[MAX_SM][MAX_SM];

    const int tx = threadIdx.x;
    const int ty = threadIdx.y;
    const int tid = ty * TILE + tx;
    const int sm_w = TILE + 2 * radius;
    const int32_t x0 = static_cast<int32_t>(blockIdx.x) * TILE - radius;
    const int32_t y0 = static_cast<int32_t>(blockIdx.y) * TILE - radius;

    for (int idx = tid; idx < sm_w * sm_w; idx += TILE * TILE) {
        const int sy = idx / sm_w;
        const int sx = idx - sy * sm_w;
        const int32_t gy = y0 + sy;
        const int32_t gx = x0 + sx;
        sh[sy][sx] = (gy >= 0 && gy < h && gx >= 0 && gx < w)
            ? rgb_out[(static_cast<int64_t>(gy) * w + gx) * 3 + 0]
            : 0u;
    }
    __syncthreads();

    const int32_t x = static_cast<int32_t>(blockIdx.x) * TILE + tx;
    const int32_t y = static_cast<int32_t>(blockIdx.y) * TILE + ty;
    if (x >= w || y >= h) return;

    uint8_t mx = 0u;
    const int side = 2 * radius + 1;
    for (int32_t dy = 0; dy < side && mx != 255u; ++dy) {
        for (int32_t dx = 0; dx < side; ++dx) {
            if (sh[ty + dy][tx + dx] == 255u) {
                mx = 255u;
                break;
            }
        }
    }
    rgb_out[(static_cast<int64_t>(y) * w + x) * 3 + 1] = mx;
}

__global__ void preproc_scribble_finalize_kernel(
    uint8_t* __restrict__ rgb_out,
    int32_t h,
    int32_t w,
    int32_t invert)
{
    const int32_t x = static_cast<int32_t>(blockIdx.x * blockDim.x + threadIdx.x);
    const int32_t y = static_cast<int32_t>(blockIdx.y * blockDim.y + threadIdx.y);
    if (x >= w || y >= h) return;

    const int64_t off = (static_cast<int64_t>(y) * w + x) * 3;
    uint8_t v = rgb_out[off + 1];
    if (invert) v = static_cast<uint8_t>(255u - v);
    rgb_out[off + 0] = v;
    rgb_out[off + 1] = v;
    rgb_out[off + 2] = v;
}

__global__ void preproc_softedge_kernel(
    const uint8_t* __restrict__ rgb_in,
    uint8_t* __restrict__ rgb_out,
    int32_t h,
    int32_t w,
    float gain,
    int32_t mode_lineart)
{
    const int32_t x = static_cast<int32_t>(blockIdx.x * blockDim.x + threadIdx.x);
    const int32_t y = static_cast<int32_t>(blockIdx.y * blockDim.y + threadIdx.y);
    if (x >= w || y >= h) return;

    float resp = 0.0f;
    if (mode_lineart == 0) {
        const float p00 = rgb_to_gray(rgb_in, h, w, y - 1, x - 1);
        const float p01 = rgb_to_gray(rgb_in, h, w, y - 1, x);
        const float p02 = rgb_to_gray(rgb_in, h, w, y - 1, x + 1);
        const float p10 = rgb_to_gray(rgb_in, h, w, y, x - 1);
        const float p12 = rgb_to_gray(rgb_in, h, w, y, x + 1);
        const float p20 = rgb_to_gray(rgb_in, h, w, y + 1, x - 1);
        const float p21 = rgb_to_gray(rgb_in, h, w, y + 1, x);
        const float p22 = rgb_to_gray(rgb_in, h, w, y + 1, x + 1);

        const float gx = (-3.0f * p00 + 3.0f * p02 - 10.0f * p10 + 10.0f * p12 - 3.0f * p20 + 3.0f * p22) * (1.0f / 16.0f);
        const float gy = (-3.0f * p00 - 10.0f * p01 - 3.0f * p02 + 3.0f * p20 + 10.0f * p21 + 3.0f * p22) * (1.0f / 16.0f);
        resp = sqrtf(fmaf(gx, gx, gy * gy)) * gain;
    } else {
        float g3 = 0.0f;
        #pragma unroll
        for (int32_t dy = -1; dy <= 1; ++dy) {
            const float wy = binom3_weight(dy);
            #pragma unroll
            for (int32_t dx = -1; dx <= 1; ++dx) {
                g3 = fmaf(wy * binom3_weight(dx), rgb_to_gray(rgb_in, h, w, y + dy, x + dx), g3);
            }
        }
        g3 *= (1.0f / 16.0f);

        float g5 = 0.0f;
        #pragma unroll
        for (int32_t dy = -2; dy <= 2; ++dy) {
            const float wy = binom5_weight(dy);
            #pragma unroll
            for (int32_t dx = -2; dx <= 2; ++dx) {
                g5 = fmaf(wy * binom5_weight(dx), rgb_to_gray(rgb_in, h, w, y + dy, x + dx), g5);
            }
        }
        g5 *= (1.0f / 256.0f);

        resp = fabsf(g3 - g5) * gain;
    }

    const uint8_t v = float_to_u8_clamped(resp);
    const int64_t off = (static_cast<int64_t>(y) * w + x) * 3;
    rgb_out[off + 0] = v;
    rgb_out[off + 1] = v;
    rgb_out[off + 2] = v;
}

__global__ void preproc_tile_u8_kernel(
    const uint8_t* __restrict__ rgb_in,
    uint8_t* __restrict__ rgb_out,
    int32_t h,
    int32_t w,
    int32_t blur_radius)
{
    // Separable 2-pass 1D box blur in shared memory: O(r) per pixel instead of O(r^2)
    // and 121x fewer global memory reads at r=16 (tile 48x48 loaded once per 16x16 CTA).
    constexpr int kBlk = 16;
    constexpr int kMaxR = 16;
    constexpr int kTile = kBlk + 2 * kMaxR;  // 48

    const int32_t tx = static_cast<int32_t>(threadIdx.x);
    const int32_t ty = static_cast<int32_t>(threadIdx.y);
    const int32_t x = static_cast<int32_t>(blockIdx.x * kBlk + tx);
    const int32_t y = static_cast<int32_t>(blockIdx.y * kBlk + ty);

    if (blur_radius == 0) {
        if (x >= w || y >= h) return;
        const int64_t dst_off = (static_cast<int64_t>(y) * w + x) * 3;
        rgb_out[dst_off + 0] = rgb_in[dst_off + 0];
        rgb_out[dst_off + 1] = rgb_in[dst_off + 1];
        rgb_out[dst_off + 2] = rgb_in[dst_off + 2];
        return;
    }

    __shared__ uint8_t sh_rgb[kTile][kTile][3];
    __shared__ uint16_t sh_h[kTile][kBlk][3];

    const int32_t r = (blur_radius > kMaxR) ? kMaxR : blur_radius;
    const int32_t tile_x0 = static_cast<int32_t>(blockIdx.x * kBlk) - r;
    const int32_t tile_y0 = static_cast<int32_t>(blockIdx.y * kBlk) - r;
    const int32_t span = kBlk + 2 * r;

    // Cooperative halo+core load into shared memory (each pixel read once from global).
    for (int32_t sy = ty; sy < span; sy += kBlk) {
        const int32_t ny = clamp_i32(tile_y0 + sy, 0, h - 1);
        const int64_t row_off = static_cast<int64_t>(ny) * w;
        for (int32_t sx = tx; sx < span; sx += kBlk) {
            const int32_t nx = clamp_i32(tile_x0 + sx, 0, w - 1);
            const int64_t src_off = (row_off + nx) * 3;
            sh_rgb[sy][sx][0] = rgb_in[src_off + 0];
            sh_rgb[sy][sx][1] = rgb_in[src_off + 1];
            sh_rgb[sy][sx][2] = rgb_in[src_off + 2];
        }
    }
    __syncthreads();

    // Pass 1: horizontal 1D box sum over [x-r, x+r] (max 33 * 255 = 8415, fits in uint16_t).
    const int32_t side = 2 * r + 1;
    for (int32_t sy = ty; sy < span; sy += kBlk) {
        uint16_t sr = 0, sg = 0, sb = 0;
        for (int32_t k = 0; k < side; ++k) {
            sr += static_cast<uint16_t>(sh_rgb[sy][tx + k][0]);
            sg += static_cast<uint16_t>(sh_rgb[sy][tx + k][1]);
            sb += static_cast<uint16_t>(sh_rgb[sy][tx + k][2]);
        }
        sh_h[sy][tx][0] = sr;
        sh_h[sy][tx][1] = sg;
        sh_h[sy][tx][2] = sb;
    }
    __syncthreads();

    if (x >= w || y >= h) return;

    // Pass 2: vertical 1D box sum over [y-r, y+r] (max 33 * 33 * 255 = 277695, fits in uint32_t).
    uint32_t tr = 0, tg = 0, tb = 0;
    for (int32_t k = 0; k < side; ++k) {
        tr += static_cast<uint32_t>(sh_h[ty + k][tx][0]);
        tg += static_cast<uint32_t>(sh_h[ty + k][tx][1]);
        tb += static_cast<uint32_t>(sh_h[ty + k][tx][2]);
    }
    const float inv_area = 1.0f / static_cast<float>(side * side);
    const int64_t dst_off = (static_cast<int64_t>(y) * w + x) * 3;
    rgb_out[dst_off + 0] = float_to_u8_clamped(static_cast<float>(tr) * inv_area);
    rgb_out[dst_off + 1] = float_to_u8_clamped(static_cast<float>(tg) * inv_area);
    rgb_out[dst_off + 2] = float_to_u8_clamped(static_cast<float>(tb) * inv_area);
}

bool preproc_grid(int32_t w, int32_t h, dim3* out_grid) {
    const int64_t gx = (static_cast<int64_t>(w) + 15) / 16;
    const int64_t gy = (static_cast<int64_t>(h) + 15) / 16;
    if (gx <= 0 || gy <= 0 || gx > 65535 || gy > 65535) return false;
    *out_grid = dim3(static_cast<unsigned>(gx), static_cast<unsigned>(gy));
    return true;
}

}  // namespace

extern "C" es_status_t es_diff_preproc_canny_u8(
    const uint8_t* rgb_in,
    uint8_t* rgb_out,
    float* scratch_f32,
    int32_t h,
    int32_t w,
    float low_thresh,
    float high_thresh,
    es_stream_t stream)
{
    if (!rgb_in || !rgb_out || rgb_in == rgb_out || !scratch_f32 || h <= 0 || w <= 0) return ES_ERR_INVALID_ARG;
    if (!isfinite(low_thresh) || !isfinite(high_thresh) || low_thresh < 0.0f || high_thresh < low_thresh) {
        return ES_ERR_INVALID_ARG;
    }

    const int64_t hw = static_cast<int64_t>(h) * w;
    float* blur = scratch_f32;
    float* mag = scratch_f32 + hw;
    float* dir = scratch_f32 + 2 * hw;

    const dim3 block(16, 16);
    dim3 grid;
    if (!preproc_grid(w, h, &grid)) return ES_ERR_INVALID_ARG;
    const cudaStream_t s = reinterpret_cast<cudaStream_t>(stream);

    preproc_canny_gauss_kernel<<<grid, block, 0, s>>>(rgb_in, blur, h, w);
    preproc_canny_sobel_kernel<<<grid, block, 0, s>>>(blur, mag, dir, h, w);
    preproc_canny_nms_kernel<<<grid, block, 0, s>>>(mag, dir, rgb_out, h, w, low_thresh, high_thresh);
    for (int p = 0; p < 16; ++p) {
        const int32_t src_ch = p & 1;
        const int32_t dst_ch = 1 - src_ch;
        preproc_canny_hysteresis_pass_kernel<<<grid, block, 0, s>>>(rgb_out, h, w, src_ch, dst_ch);
    }
    preproc_canny_finalize_kernel<<<grid, block, 0, s>>>(rgb_out, h, w);
    return (cudaGetLastError() == cudaSuccess) ? ES_OK : ES_ERR_CUDA;
}

extern "C" es_status_t es_diff_preproc_scribble_u8(
    const uint8_t* rgb_in,
    uint8_t* rgb_out,
    int32_t h,
    int32_t w,
    int32_t invert,
    int32_t dilate_radius,
    uint8_t threshold,
    es_stream_t stream)
{
    if (!rgb_in || !rgb_out || rgb_in == rgb_out || h <= 0 || w <= 0) return ES_ERR_INVALID_ARG;
    if (dilate_radius < 0 || dilate_radius > 16) return ES_ERR_INVALID_ARG;

    const dim3 block(16, 16);
    dim3 grid;
    if (!preproc_grid(w, h, &grid)) return ES_ERR_INVALID_ARG;
    const cudaStream_t s = reinterpret_cast<cudaStream_t>(stream);

    if (dilate_radius == 0) {
        preproc_scribble_edge_kernel<<<grid, block, 0, s>>>(
            rgb_in, rgb_out, h, w, invert, 1, threshold);
    } else {
        preproc_scribble_edge_kernel<<<grid, block, 0, s>>>(
            rgb_in, rgb_out, h, w, invert, 0, threshold);
        if (dilate_radius == 1) {
            preproc_scribble_dilate_r1_kernel<<<grid, block, 0, s>>>(rgb_out, h, w);
        } else {
            preproc_scribble_dilate_kernel<<<grid, block, 0, s>>>(
                rgb_out, h, w, dilate_radius);
        }
        preproc_scribble_finalize_kernel<<<grid, block, 0, s>>>(
            rgb_out, h, w, invert);
    }
    return (cudaGetLastError() == cudaSuccess) ? ES_OK : ES_ERR_CUDA;
}

extern "C" es_status_t es_diff_preproc_softedge_u8(
    const uint8_t* rgb_in,
    uint8_t* rgb_out,
    int32_t h,
    int32_t w,
    float gain,
    int32_t mode_lineart,
    es_stream_t stream)
{
    if (!rgb_in || !rgb_out || rgb_in == rgb_out || h <= 0 || w <= 0) return ES_ERR_INVALID_ARG;
    if (!isfinite(gain) || gain < 0.0f) return ES_ERR_INVALID_ARG;

    const dim3 block(16, 16);
    dim3 grid;
    if (!preproc_grid(w, h, &grid)) return ES_ERR_INVALID_ARG;
    preproc_softedge_kernel<<<grid, block, 0, reinterpret_cast<cudaStream_t>(stream)>>>(
        rgb_in, rgb_out, h, w, gain, mode_lineart);
    return (cudaGetLastError() == cudaSuccess) ? ES_OK : ES_ERR_CUDA;
}

extern "C" es_status_t es_diff_preproc_tile_u8(
    const uint8_t* rgb_in,
    uint8_t* rgb_out,
    int32_t h,
    int32_t w,
    int32_t blur_radius,
    es_stream_t stream)
{
    if (!rgb_in || !rgb_out || rgb_in == rgb_out || h <= 0 || w <= 0) return ES_ERR_INVALID_ARG;
    if (blur_radius < 0 || blur_radius > 16) return ES_ERR_INVALID_ARG;

    const dim3 block(16, 16);
    dim3 grid;
    if (!preproc_grid(w, h, &grid)) return ES_ERR_INVALID_ARG;
    preproc_tile_u8_kernel<<<grid, block, 0, reinterpret_cast<cudaStream_t>(stream)>>>(
        rgb_in, rgb_out, h, w, blur_radius);
    return (cudaGetLastError() == cudaSuccess) ? ES_OK : ES_ERR_CUDA;
}
