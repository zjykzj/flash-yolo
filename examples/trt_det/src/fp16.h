// fp16.h — IEEE-754 fp32 <-> fp16 bit conversion, round-to-nearest-even.
// Host-side, CUDA-free: the fp16 TensorRT engines take a half-precision input
// tensor, which is packed here into uint16_t before the H2D copy. Kept out of
// CUDA headers so the unit tests run on machines without a GPU driver.
#pragma once

#include <cstdint>
#include <cstring>

inline uint16_t fp32_to_fp16_bits(float f) {
    uint32_t u;
    std::memcpy(&u, &f, 4);
    uint16_t sign = (uint16_t)((u >> 16) & 0x8000u);
    uint32_t exp = (u >> 23) & 0xFFu;
    uint32_t mant = u & 0x7FFFFFu;
    if (exp == 0xFF) {  // inf / nan
        uint16_t r = (uint16_t)(sign | 0x7C00u);
        if (mant) r |= 0x0200u;  // keep nan quiet
        return r;
    }
    if (exp == 0) return sign;  // fp32 subnormals are all below the half subnormal minimum
    int e = (int)exp - 127 + 15;  // half exponent
    if (e >= 0x1F) return (uint16_t)(sign | 0x7C00u);  // overflow -> inf
    if (e <= 0) {  // half subnormal: value = (1.mant) * 2^(e-15), keep RNE
        int shift = 14 - e;
        uint32_t m = 0x800000u | mant;
        if (shift >= 24) return sign;
        uint32_t half = m >> shift;
        uint32_t rem = m & ((1u << shift) - 1);
        uint32_t mid = 1u << (shift - 1);
        if (rem > mid || (rem == mid && (half & 1))) ++half;
        return (uint16_t)(sign | half);
    }
    uint32_t half = mant >> 13;
    uint32_t rem = mant & 0x1FFFu;
    if (rem > 0x1000u || (rem == 0x1000u && (half & 1))) ++half;
    if (half == 0x400u) {  // mantissa overflow -> carry into exponent
        ++e;
        half = 0;
        if (e >= 0x1F) return (uint16_t)(sign | 0x7C00u);
    }
    return (uint16_t)(sign | ((uint32_t)e << 10) | half);
}

inline float fp16_bits_to_fp32(uint16_t h) {
    uint32_t sign = (uint32_t)(h & 0x8000u) << 16;
    uint32_t exp = (h >> 10) & 0x1Fu;
    uint32_t mant = h & 0x3FFu;
    uint32_t u;
    if (exp == 0) {
        if (mant == 0) {
            u = sign;
        } else {  // subnormal: normalize to fp32
            int shift = 0;
            uint32_t m = mant;
            while (!(m & 0x400u)) {
                m <<= 1;
                ++shift;
            }
            m &= 0x3FFu;
            u = sign | ((uint32_t)(113 - shift) << 23) | (m << 13);
        }
    } else if (exp == 0x1F) {
        u = sign | 0x7F800000u | (mant << 13);
    } else {
        u = sign | ((exp + 127 - 15) << 23) | (mant << 13);
    }
    float f;
    std::memcpy(&f, &u, 4);
    return f;
}
