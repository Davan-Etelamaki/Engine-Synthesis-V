#pragma once
// Draft LM-head screening constants and shared device helpers.
// Caller must include common/es_stream_scratch.cuh at file scope before this header.
inline constexpr int32_t DRAFT_CTRL_START = 248044;
inline constexpr int32_t DRAFT_CTRL_COUNT = 32;
inline constexpr int32_t DRAFT_MAX_CTAS = 256;
inline constexpr int32_t DRAFT_MAX_SUPP = 1024;
inline constexpr int32_t DRAFT_SUPP_CTAS = 32;
inline constexpr int32_t DRAFT_MAX_K = 8192;

inline constexpr int32_t SCREEN_MAX_ROWS = 16;
inline constexpr int32_t SCREEN_MAX_BLOCKS = 4096;
inline constexpr int32_t SCREEN_RESCORE_CTAS = 188;

inline constexpr int32_t kLmScreenMaxStreams = 16;

struct LmScreenScratch {
    bool assigned = false;
    bool pinned_by_graph = false;
    cudaStream_t stream = nullptr;
    float* d_block_u = nullptr;      // [SCREEN_MAX_ROWS * SCREEN_MAX_BLOCKS]
    float* d_block_l = nullptr;      // [SCREEN_MAX_ROWS * SCREEN_MAX_BLOCKS]
    int32_t* d_surv_blocks = nullptr;// [SCREEN_MAX_ROWS * SCREEN_MAX_BLOCKS]
    int32_t* d_num_surv = nullptr;   // [SCREEN_MAX_ROWS]
    uint64_t* d_best_key = nullptr;  // [SCREEN_MAX_ROWS]
    int32_t* d_done_cnt = nullptr;   // [SCREEN_MAX_ROWS]
    int32_t* d_xq_e = nullptr;       // [SCREEN_MAX_ROWS * (DRAFT_MAX_K / 8)]
    int32_t* d_xq_o = nullptr;       // [SCREEN_MAX_ROWS * (DRAFT_MAX_K / 8)]
    float* d_xs = nullptr;           // [SCREEN_MAX_ROWS * (DRAFT_MAX_K / 128)]
    float* d_sx2 = nullptr;          // [SCREEN_MAX_ROWS * (DRAFT_MAX_K / 128)]
    int32_t* d_sx_q = nullptr;       // [SCREEN_MAX_ROWS * (DRAFT_MAX_K / 128)]
    float* d_red_vals = nullptr;     // [DRAFT_MAX_CTAS + DRAFT_MAX_SUPP]
    int32_t* d_red_idxs = nullptr;   // [DRAFT_MAX_CTAS + DRAFT_MAX_SUPP]
    half* d_had_x = nullptr;         // [HAD_X_SCRATCH_CAP]
};

// Per-(device, stream) scratch slots. The full slot pool is prewarmed outside
// capture on the first eager call, so any captured stream gets its own exclusive
// prewarmed slot with zero capture-time cudaMalloc (no cross-stream/graph aliasing).
struct LmScreenDevPool {
    bool ready = false;
    LmScreenScratch slots[kLmScreenMaxStreams];
};

static LmScreenDevPool s_screen_pool[16];
static es_internal::EsRetiredBuf* s_screen_retired[16] = {};
static std::mutex s_screen_scratch_mu;

static void lm_screen_free_slot_ptrs(LmScreenScratch& s, int dev) {
    auto free_p = [dev](auto*& p) {
        if (p) {
            es_internal::es_free_buf_on_dev(dev, p);
            p = nullptr;
        }
    };
    free_p(s.d_block_u);
    free_p(s.d_block_l);
    free_p(s.d_surv_blocks);
    free_p(s.d_num_surv);
    free_p(s.d_best_key);
    free_p(s.d_done_cnt);
    free_p(s.d_xq_e);
    free_p(s.d_xq_o);
    free_p(s.d_xs);
    free_p(s.d_sx2);
    free_p(s.d_sx_q);
    free_p(s.d_red_vals);
    free_p(s.d_red_idxs);
    free_p(s.d_had_x);
}

static void lm_screen_retire_slot_ptrs(LmScreenScratch& s, int dev) {
    auto ret_p = [dev](auto*& p) {
        if (p) {
            s_screen_retired[dev] = new es_internal::EsRetiredBuf{p, s_screen_retired[dev]};
            p = nullptr;
        }
    };
    ret_p(s.d_block_u);
    ret_p(s.d_block_l);
    ret_p(s.d_surv_blocks);
    ret_p(s.d_num_surv);
    ret_p(s.d_best_key);
    ret_p(s.d_done_cnt);
    ret_p(s.d_xq_e);
    ret_p(s.d_xq_o);
    ret_p(s.d_xs);
    ret_p(s.d_sx2);
    ret_p(s.d_sx_q);
    ret_p(s.d_red_vals);
    ret_p(s.d_red_idxs);
    ret_p(s.d_had_x);
}

static void lm_screen_on_unpin(int dev, cudaStream_t s) {
    if (dev < 0 || dev >= 16) return;
    bool should_drain = false;
    {
        std::lock_guard<std::mutex> lock(s_screen_scratch_mu);
        LmScreenDevPool& pool = s_screen_pool[dev];
        for (int i = 0; i < kLmScreenMaxStreams; ++i) {
            if (pool.slots[i].assigned && pool.slots[i].stream == s) {
                pool.slots[i].pinned_by_graph = false;
            }
        }
        should_drain = (s_screen_retired[dev] != nullptr);
    }
    if (should_drain && es_internal::es_dev_active_captured_graphs(dev) == 0) {
        (void)es_internal::es_drain_retired_bufs_device_wide(s_screen_retired, s_screen_scratch_mu, dev);
    }
}

static void lm_screen_on_release(int cur_dev, cudaStream_t s) {
    bool drain_dev[16] = {};
    int32_t active[16] = {};
    for (int dev = 0; dev < 16; ++dev) {
        if (s != nullptr && cur_dev >= 0 && dev != cur_dev) continue;
        active[dev] = es_internal::es_dev_active_captured_graphs(dev);
    }
    {
        std::lock_guard<std::mutex> lock(s_screen_scratch_mu);
        for (int dev = 0; dev < 16; ++dev) {
            if (s != nullptr && cur_dev >= 0 && dev != cur_dev) continue;
            LmScreenDevPool& pool = s_screen_pool[dev];
            bool touched = false;
            bool released_pinned = false;
            bool any_pinned_left = false;
            for (int i = 0; i < kLmScreenMaxStreams; ++i) {
                if (!pool.slots[i].assigned) continue;
                if (pool.slots[i].stream != s) {
                    if (pool.slots[i].pinned_by_graph) any_pinned_left = true;
                    continue;
                }
                touched = true;
                if (pool.slots[i].pinned_by_graph) released_pinned = true;
                if (pool.slots[i].pinned_by_graph || active[dev] > 0) {
                    lm_screen_retire_slot_ptrs(pool.slots[i], dev);
                    pool.slots[i] = LmScreenScratch{};
                } else {
                    pool.slots[i].assigned = false;
                    pool.slots[i].stream = nullptr;
                }
            }
            if (touched && !released_pinned && !any_pinned_left &&
                active[dev] == 0 && s_screen_retired[dev] != nullptr) {
                drain_dev[dev] = true;
            }
        }
    }
    for (int dev = 0; dev < 16; ++dev) {
        if (drain_dev[dev]) {
            (void)es_internal::es_drain_retired_bufs_device_wide(s_screen_retired, s_screen_scratch_mu, dev);
        }
    }
}

static bool lm_screen_alloc_slot(LmScreenScratch& sc) {
    const size_t blk_cap = (size_t)SCREEN_MAX_ROWS * (size_t)SCREEN_MAX_BLOCKS;
    const size_t q_cap = (size_t)SCREEN_MAX_ROWS * (size_t)(DRAFT_MAX_K / 8);
    const size_t g_cap = (size_t)SCREEN_MAX_ROWS * (size_t)(DRAFT_MAX_K / 128);
    const size_t red_cap = (size_t)(DRAFT_MAX_CTAS + DRAFT_MAX_SUPP);
    if (cudaMalloc(&sc.d_block_u, blk_cap * sizeof(float)) != cudaSuccess ||
        cudaMalloc(&sc.d_block_l, blk_cap * sizeof(float)) != cudaSuccess ||
        cudaMalloc(&sc.d_surv_blocks, blk_cap * sizeof(int32_t)) != cudaSuccess ||
        cudaMalloc(&sc.d_num_surv, (size_t)SCREEN_MAX_ROWS * sizeof(int32_t)) != cudaSuccess ||
        cudaMalloc(&sc.d_best_key, (size_t)SCREEN_MAX_ROWS * sizeof(uint64_t)) != cudaSuccess ||
        cudaMalloc(&sc.d_done_cnt, (size_t)SCREEN_MAX_ROWS * sizeof(int32_t)) != cudaSuccess ||
        cudaMalloc(&sc.d_xq_e, q_cap * sizeof(int32_t)) != cudaSuccess ||
        cudaMalloc(&sc.d_xq_o, q_cap * sizeof(int32_t)) != cudaSuccess ||
        cudaMalloc(&sc.d_xs, g_cap * sizeof(float)) != cudaSuccess ||
        cudaMalloc(&sc.d_sx2, g_cap * sizeof(float)) != cudaSuccess ||
        cudaMalloc(&sc.d_sx_q, g_cap * sizeof(int32_t)) != cudaSuccess ||
        cudaMalloc(&sc.d_red_vals, red_cap * sizeof(float)) != cudaSuccess ||
        cudaMalloc(&sc.d_red_idxs, red_cap * sizeof(int32_t)) != cudaSuccess ||
        cudaMalloc(&sc.d_had_x, es_internal::HAD_X_SCRATCH_CAP * sizeof(half)) != cudaSuccess) {
        (void)cudaGetLastError();
        auto free_p = [](auto*& p) {
            if (p) {
                cudaFree(p);
                p = nullptr;
            }
        };
        free_p(sc.d_block_u);
        free_p(sc.d_block_l);
        free_p(sc.d_surv_blocks);
        free_p(sc.d_num_surv);
        free_p(sc.d_best_key);
        free_p(sc.d_done_cnt);
        free_p(sc.d_xq_e);
        free_p(sc.d_xq_o);
        free_p(sc.d_xs);
        free_p(sc.d_sx2);
        free_p(sc.d_sx_q);
        free_p(sc.d_red_vals);
        free_p(sc.d_red_idxs);
        free_p(sc.d_had_x);
        return false;
    }
    return true;
}

static LmScreenScratch* get_lm_screen_scratch(cudaStream_t cu_stream) {
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 16) return nullptr;
    bool capturing = false;
    if (!es_internal::es_stream_capture_query(cu_stream, &capturing)) return nullptr;
    es_internal::es_register_stream_graph_unpin_cb(&lm_screen_on_unpin);
    es_internal::es_register_stream_release_cb(&lm_screen_on_release);
    LmScreenDevPool& pool = s_screen_pool[dev];
    std::lock_guard<std::mutex> lock(s_screen_scratch_mu);
    if (!pool.ready) {
        if (capturing) {
            return nullptr;
        }
        for (int i = 0; i < kLmScreenMaxStreams; ++i) {
            if (!pool.slots[i].d_block_u && !lm_screen_alloc_slot(pool.slots[i])) {
                for (int j = 0; j < i; ++j) {
                    if (!pool.slots[j].assigned) {
                        lm_screen_free_slot_ptrs(pool.slots[j], dev);
                        pool.slots[j] = LmScreenScratch{};
                    }
                }
                return nullptr;
            }
        }
        pool.ready = true;
    }
    int free_idx = -1;
    int empty_idx = -1;
    for (int i = 0; i < kLmScreenMaxStreams; ++i) {
        if (pool.slots[i].assigned && pool.slots[i].stream == cu_stream) {
            if (capturing) pool.slots[i].pinned_by_graph = true;
            return &pool.slots[i];
        }
        if (!pool.slots[i].assigned && pool.slots[i].d_block_u && free_idx < 0) free_idx = i;
        if (!pool.slots[i].assigned && !pool.slots[i].d_block_u && empty_idx < 0) empty_idx = i;
    }
    if (free_idx < 0) {
        if (capturing || empty_idx < 0) return nullptr;
        if (!lm_screen_alloc_slot(pool.slots[empty_idx])) return nullptr;
        free_idx = empty_idx;
    }
    pool.slots[free_idx].assigned = true;
    pool.slots[free_idx].pinned_by_graph = capturing;
    pool.slots[free_idx].stream = cu_stream;
    return &pool.slots[free_idx];
}
