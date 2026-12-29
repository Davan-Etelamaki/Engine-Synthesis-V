#ifndef ES_CRC32C_HW_HELPER_H
#define ES_CRC32C_HW_HELPER_H

#include <stdint.h>

#if (defined(__x86_64__) || defined(_M_X64)) && defined(__SSE4_2__)
#define ESV_HAS_HW_CRC32C 1
#elif defined(__aarch64__) && defined(__ARM_FEATURE_CRC32)
#define ESV_HAS_HW_CRC32C 1
#else
#define ESV_HAS_HW_CRC32C 0
#endif

static inline uint32_t esv_crc32c_hw(const uint8_t* data, uint64_t len);

#if !defined(V3CACHE_NATIVE_INTERFACE) || defined(V3CACHE_NATIVE_OWNER)
#if (defined(__x86_64__) || defined(_M_X64)) && defined(__SSE4_2__)
static inline uint32_t esv_crc32c_hw(const uint8_t* data, uint64_t len) {
    uint64_t crc = 0xffffffffULL;
    uint64_t i = 0;
    while (i + 8 <= len) {
        uint64_t v = 0;
        __builtin_memcpy(&v, data + i, 8);
        crc = __builtin_ia32_crc32di(crc, v);
        i += 8;
    }
    while (i < len) {
        crc = __builtin_ia32_crc32qi((uint32_t)crc, data[i]);
        i++;
    }
    return ~(uint32_t)crc;
}
#elif defined(__aarch64__) && defined(__ARM_FEATURE_CRC32)
#include <arm_acle.h>
static inline uint32_t esv_crc32c_hw(const uint8_t* data, uint64_t len) {
    uint32_t crc = 0xffffffffU;
    uint64_t i = 0;
    while (i + 8 <= len) {
        uint64_t v = 0;
        __builtin_memcpy(&v, data + i, 8);
        crc = __crc32cd(crc, v);
        i += 8;
    }
    while (i < len) {
        crc = __crc32cb(crc, data[i]);
        i++;
    }
    return ~crc;
}
#else
static inline uint32_t esv_crc32c_hw(const uint8_t* data, uint64_t len) {
    (void)data;
    (void)len;
    return 0U;
}
#endif
#endif /* !defined(V3CACHE_NATIVE_INTERFACE) || defined(V3CACHE_NATIVE_OWNER) */

#endif
