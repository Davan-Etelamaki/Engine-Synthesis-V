#pragma once
// Stream-safe 4-way set-associative VRAM hot-slot tag table, overflow-checked
// promotion bitmap enqueue, protect-decode admission policy, and writeback DMA
// helpers for KV and MoE tiers.
// Invariants:
//   - NEVER use __ldg() on mutable hot_tags, promote_bm, or dirty_bm buffers.
//   - Always issue __threadfence() before device publication atomics and
//     __threadfence_system() before clearing dirty bits for mapped host writes.
//   - Guard all shift widths, negative indices, and integer arithmetic bounds.

#include "common/es_stream_scratch.cuh"
#include <cuda_runtime.h>
#include <stdint.h>

namespace es_kv_hot {

constexpr uint32_t kMaxBlockId = 0x00FFFFFFu;  // 24-bit block id
constexpr uint32_t kHotShift = 24u;
constexpr uint32_t kHotMask = 0x0Fu;
constexpr uint32_t kTagValidBit = 0x10000000u;
constexpr uint32_t kEmptyTag = 0u;
constexpr int32_t kAssocWays = 4;

constexpr uint32_t kAdmitAlways = 0u;
constexpr uint32_t kAdmitProtectDecode = 1u;
constexpr uint32_t kAdmitBypass = 2u;
constexpr uint32_t kAdmitWritebackDmaFlag = 0x100u;

constexpr uint32_t kProtectDecodeMaxEvictHot = 3u;  // pages with hot >= 4 stay pinned

__device__ __forceinline__ uint32_t pack_tag(uint32_t phys_block, uint32_t hot) {
    return kTagValidBit | ((hot & kHotMask) << kHotShift) | (phys_block & kMaxBlockId);
}

__device__ __forceinline__ bool tag_valid(uint32_t tag) {
    return (tag & kTagValidBit) != 0u;
}

__device__ __forceinline__ uint32_t tag_block(uint32_t tag) {
    return tag & kMaxBlockId;
}

__device__ __forceinline__ uint32_t tag_hot(uint32_t tag) {
    return (tag >> kHotShift) & kHotMask;
}

__device__ __forceinline__ uint32_t load_mutable_u32(const uint32_t* ptr) {
    // Plain/volatile global read so mutable tag/bitmap arrays never alias RO __ldg cache.
    return *reinterpret_cast<const volatile uint32_t*>(ptr);
}

__device__ __forceinline__ void mark_dirty_bit(
    uint32_t* dirty_bm,
    int32_t dirty_bm_words,
    int32_t slot)
{
    if (!dirty_bm || dirty_bm_words <= 0 || slot < 0) return;
    const int32_t wi = slot >> 5;
    if (wi >= 0 && wi < dirty_bm_words) {
        __threadfence();
        (void)atomicOr(dirty_bm + wi, 1u << static_cast<uint32_t>(slot & 31));
    }
}

__device__ __forceinline__ void mark_hot_page_recency(
    int32_t* hot_page_recency,
    int32_t num_pages,
    int32_t chosen,
    int32_t page_blocks,
    int32_t token_pos)
{
    if (!hot_page_recency || num_pages <= 0 || page_blocks <= 0 || chosen < 0) return;
    const int32_t pg = chosen / page_blocks;
    if (pg >= 0 && pg < num_pages) {
        __threadfence();
        atomicMax(hot_page_recency + pg, token_pos);
    }
}

__device__ __forceinline__ int32_t hot_set_base(
    uint32_t phys_block,
    int32_t num_sets,
    int32_t pin_blocks)
{
    if (num_sets <= 0) return -1;
    if (pin_blocks > 0 && phys_block < static_cast<uint32_t>(pin_blocks)) {
        return static_cast<int32_t>(phys_block);
    }
    return static_cast<int32_t>(phys_block % static_cast<uint32_t>(num_sets));
}

// Probes a 4-way set-associative mutable hot_tags table without __ldg().
// Returns matching slot index [0 .. total_slots-1], or -1 on miss/invalid args.
__device__ __forceinline__ int32_t probe_hot_tag_4way(
    const uint32_t* hot_tags,
    int32_t num_sets,
    int32_t pin_blocks,
    uint32_t phys_block)
{
    if (!hot_tags || num_sets <= 0 || phys_block > kMaxBlockId) return -1;
    if (pin_blocks > 0 && phys_block < static_cast<uint32_t>(pin_blocks)) {
        const uint32_t tag = load_mutable_u32(hot_tags + phys_block);
        return (tag_valid(tag) && tag_block(tag) == phys_block)
            ? static_cast<int32_t>(phys_block)
            : -1;
    }
    const int32_t set_idx = hot_set_base(phys_block, num_sets, pin_blocks);
    if (set_idx < 0) return -1;
    const int64_t base = static_cast<int64_t>(pin_blocks > 0 ? pin_blocks : 0) +
                         static_cast<int64_t>(set_idx) * kAssocWays;
    #pragma unroll
    for (int32_t w = 0; w < kAssocWays; ++w) {
        const uint32_t tag = load_mutable_u32(hot_tags + base + w);
        if (tag_valid(tag) && tag_block(tag) == phys_block) {
            return static_cast<int32_t>(base + w);
        }
    }
    return -1;
}

// Overflow-checked admission into direct-mapped pin region or 4-way hot_tags
// honoring kAdmitProtectDecode. Deduplicates concurrent CAS races so at most
// one way in a set can hold a given phys_block.
// Returns admitted slot index >= 0, or -1 if bypassed or all 4 ways are protected.
__device__ __forceinline__ int32_t admit_hot_slot_4way(
    uint32_t* hot_tags,
    uint32_t* dirty_bm,
    int32_t dirty_bm_words,
    int32_t num_sets,
    int32_t pin_blocks,
    uint32_t phys_block,
    uint32_t admit_mode)
{
    const uint32_t base_mode = admit_mode & 0xFFu;
    const bool writeback_dma = (admit_mode & kAdmitWritebackDmaFlag) != 0u;
    if (!hot_tags || num_sets <= 0 || phys_block > kMaxBlockId || base_mode == kAdmitBypass) {
        return -1;
    }
    const uint32_t admit_hot = (base_mode == kAdmitProtectDecode) ? 1u : 2u;
    const uint32_t max_evict_hot = (base_mode == kAdmitProtectDecode) ? kProtectDecodeMaxEvictHot : kHotMask;
    const uint32_t new_tag = pack_tag(phys_block, admit_hot);

    // Direct-mapped guaranteed pinned slot: always admit/probe at hot_tags[phys_block].
    if (pin_blocks > 0 && phys_block < static_cast<uint32_t>(pin_blocks)) {
        const int32_t slot = static_cast<int32_t>(phys_block);
        uint32_t cur = load_mutable_u32(hot_tags + slot);
        while (true) {
            if (tag_valid(cur) && tag_block(cur) == phys_block) {
                const uint32_t h = tag_hot(cur);
                if (h < kHotMask) {
                    (void)atomicCAS(hot_tags + slot, cur, pack_tag(phys_block, h + 1u));
                }
                break;
            }
            const uint32_t obs = atomicCAS(hot_tags + slot, cur, new_tag);
            if (obs == cur) break;
            cur = obs;
        }
        if (writeback_dma) mark_dirty_bit(dirty_bm, dirty_bm_words, slot);
        return slot;
    }

    const int32_t set_idx = hot_set_base(phys_block, num_sets, pin_blocks);
    if (set_idx < 0) return -1;
    const int64_t base = static_cast<int64_t>(pin_blocks > 0 ? pin_blocks : 0) +
                         static_cast<int64_t>(set_idx) * kAssocWays;

    // Fast hit check.
    #pragma unroll
    for (int32_t w = 0; w < kAssocWays; ++w) {
        const int32_t slot = static_cast<int32_t>(base + w);
        const uint32_t cur = load_mutable_u32(hot_tags + slot);
        if (tag_valid(cur) && tag_block(cur) == phys_block) {
            const uint32_t h = tag_hot(cur);
            if (h < kHotMask) {
                (void)atomicCAS(hot_tags + slot, cur, pack_tag(phys_block, h + 1u));
            }
            if (writeback_dma) mark_dirty_bit(dirty_bm, dirty_bm_words, slot);
            return slot;
        }
    }

    // Prefer empty slot first, then coldest evictable way <= max_evict_hot.
    // Re-check for duplicate insertions whenever a CAS loses a race.
    int32_t victim_way = -1;
    uint32_t victim_tag = 0u;
    uint32_t victim_hot = kHotMask + 1u;
    #pragma unroll
    for (int32_t w = 0; w < kAssocWays; ++w) {
        const int32_t slot = static_cast<int32_t>(base + w);
        const uint32_t cur = load_mutable_u32(hot_tags + slot);
        if (!tag_valid(cur)) {
            const uint32_t obs = atomicCAS(hot_tags + slot, cur, new_tag);
            if (obs == cur) {
                // Ensure our CAS store is visible before probing peers for duplicate ways.
                __threadfence();
                const int32_t earlier = probe_hot_tag_4way(hot_tags, num_sets, pin_blocks, phys_block);
                if (earlier >= 0 && earlier != slot) {
                    (void)atomicCAS(hot_tags + slot, new_tag, kEmptyTag);
                    if (writeback_dma) mark_dirty_bit(dirty_bm, dirty_bm_words, earlier);
                    return earlier;
                }
                if (writeback_dma) mark_dirty_bit(dirty_bm, dirty_bm_words, slot);
                return slot;
            }
            if (tag_valid(obs) && tag_block(obs) == phys_block) {
                if (writeback_dma) mark_dirty_bit(dirty_bm, dirty_bm_words, slot);
                return slot;
            }
            const uint32_t obs_h = tag_hot(obs);
            if (tag_valid(obs) && obs_h <= max_evict_hot && obs_h < victim_hot) {
                victim_hot = obs_h;
                victim_way = w;
                victim_tag = obs;
            }
        } else if (tag_block(cur) == phys_block) {
            if (writeback_dma) mark_dirty_bit(dirty_bm, dirty_bm_words, slot);
            return slot;
        } else {
            const uint32_t h = tag_hot(cur);
            if (h <= max_evict_hot && h < victim_hot) {
                victim_hot = h;
                victim_way = w;
                victim_tag = cur;
            }
        }
    }
    if (victim_way >= 0) {
        const int32_t slot = static_cast<int32_t>(base + victim_way);
        const uint32_t obs = atomicCAS(hot_tags + slot, victim_tag, new_tag);
        if (obs == victim_tag) {
            // Ensure our CAS store is visible before probing peers for duplicate ways.
            __threadfence();
            const int32_t earlier = probe_hot_tag_4way(hot_tags, num_sets, pin_blocks, phys_block);
            if (earlier >= 0 && earlier != slot) {
                (void)atomicCAS(hot_tags + slot, new_tag, kEmptyTag);
                if (writeback_dma) mark_dirty_bit(dirty_bm, dirty_bm_words, earlier);
                return earlier;
            }
            if (writeback_dma) mark_dirty_bit(dirty_bm, dirty_bm_words, slot);
            return slot;
        }
        if (tag_valid(obs) && tag_block(obs) == phys_block) {
            if (writeback_dma) mark_dirty_bit(dirty_bm, dirty_bm_words, slot);
            return slot;
        }
    }
    const int32_t race_hit = probe_hot_tag_4way(hot_tags, num_sets, pin_blocks, phys_block);
    if (race_hit >= 0 && writeback_dma) {
        mark_dirty_bit(dirty_bm, dirty_bm_words, race_hit);
    }
    return race_hit;
}

// Overflow-checked promote_bm enqueue:
//   - Rejects negative slot, OOB word_idx, phys_block > kMaxBlockId, max_q <= 0.
//   - Claims promote_bm bit via atomicOr BEFORE reserving promote_count so
//     dedup collisions never waste a queue slot (-1 hole); clears the bit via
//     atomicAnd if the queue is already full so overflow never leaves a stale bit
//     or inflates promote_count past max_q.
//   - Issues __threadfence() before releasing ownership of the queued entry.
__device__ __forceinline__ bool promote_enqueue_checked(
    uint32_t* promote_bm,
    int32_t bm_words,
    int32_t* promote_count,
    int32_t* promote_slots,
    uint32_t* promote_blocks,
    int32_t max_q,
    int32_t slot,
    uint32_t phys_block)
{
    if (!promote_bm || !promote_count || !promote_slots || !promote_blocks) return false;
    if (slot < 0 || bm_words <= 0 || max_q <= 0 || phys_block > kMaxBlockId) return false;
    const int32_t word_idx = slot >> 5;
    if (word_idx < 0 || word_idx >= bm_words) return false;
    const uint32_t mask = 1u << static_cast<uint32_t>(slot & 31);

    if ((load_mutable_u32(promote_bm + word_idx) & mask) != 0u) {
        return false;
    }

    const uint32_t prev = atomicOr(promote_bm + word_idx, mask);
    if ((prev & mask) != 0u) {
        return false;
    }

    // Reserve a dense queue entry strictly bounded by [0, max_q).
    int32_t qidx = -1;
    while (true) {
        int32_t cur = *reinterpret_cast<const volatile int32_t*>(promote_count);
        if (cur < 0 || cur >= max_q) {
            (void)atomicAnd(promote_bm + word_idx, ~mask);
            __threadfence();
            return false;
        }
        if (atomicCAS(promote_count, cur, cur + 1) == cur) {
            qidx = cur;
            break;
        }
    }

    promote_slots[qidx] = slot;
    promote_blocks[qidx] = phys_block;
    __threadfence();
    return true;
}

// Coalesced 16-byte burst writeback helper for dirty VRAM hot slots.
// IMPORTANT: ALL threads in the CTA must enter this function uniformly (__syncthreads).
// Uses __threadfence_system() after payload stores so mapped host / PCIe pinned
// memory writes are globally visible before clearing the dirty bit.
__device__ __forceinline__ bool writeback_dma_flush_slot(
    uint4* dst_host_row,
    const uint4* src_dev_row,
    uint32_t num_vec4,
    uint32_t* dirty_bm,
    int32_t dirty_bm_words,
    int32_t slot,
    int32_t lane,
    int32_t stride)
{
    if (!dst_host_row || !src_dev_row || slot < 0 || stride <= 0) return false;
    for (uint32_t i = static_cast<uint32_t>(lane); i < num_vec4; i += static_cast<uint32_t>(stride)) {
        dst_host_row[i] = src_dev_row[i];
    }
    __syncthreads();
    if (lane == 0 && dirty_bm && dirty_bm_words > 0) {
        const int32_t wi = slot >> 5;
        if (wi >= 0 && wi < dirty_bm_words) {
            __threadfence_system();
            (void)atomicAnd(dirty_bm + wi, ~(1u << static_cast<uint32_t>(slot & 31)));
        }
    }
    return true;
}

}  // namespace es_kv_hot
