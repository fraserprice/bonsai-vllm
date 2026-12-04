// PTQ1_0 weights: ternary at group 128, 5 trits per byte (1.75 bpw with the fp16 group scale),
// the same packing as llama.cpp's PTQ1_0 (PrismML fork, quantize_row_ptq1_0_ref).
//
// One 128-group of one row is 26 bytes: qs[24] (5 trits each) + qh[2] (4 trits each). A byte holds
// ceil(256 * v / 243) where v = sum of its trits t_i * 3^(4-i), most significant trit first.
// Value index k (0..127) of the group:
//   k = 16n + m          digit n of qs[m]         (m < 16)
//   k = 80 + 8n + m      digit n of qs[16 + m]    (m < 8)
//   k = 120 + 2n + h     digit n of qh[h]         (n < 4)
// Digit n of byte b is ((b * 3^n) mod 256) * 3 >> 8, a code 0..2 for the value code - 1.
//
// Blocked layout on the GPU (see kernels.block_layout_ptq1): per (32-row block rb, group g) a region
// of 832 bytes at (rb * groups + g) * 832: qs of the 32 rows (32 x 24 bytes, row-major), then qh
// (32 x 2 bytes).
#pragma once
#include <stdint.h>

#ifndef PTQ1_HD
#define PTQ1_HD __host__ __device__ __forceinline__
#endif

constexpr int kPtq1Region = 832;
constexpr int kPtq1QhOffset = 768;

// Successive digits (most significant first) of the 4 bytes of x, one digit per byte lane. Even and
// odd bytes ride in 16-bit fields; each step multiplies by 3 (3 * 255 < 2^16, no carry between
// fields), the high byte of each field is the digit and the low byte carries on.
struct Ptq1Digits {
    uint32_t e, o;
    PTQ1_HD explicit Ptq1Digits(uint32_t x) : e(x & 0x00FF00FFu), o((x >> 8) & 0x00FF00FFu) {}
    PTQ1_HD uint32_t next() {
        const uint32_t te = e * 3u, to = o * 3u;
        e = te & 0x00FF00FFu;
        o = to & 0x00FF00FFu;
#if defined(__CUDA_ARCH__)
        return __byte_perm(te, to, 0x7351);  // digit of byte i in lane i
#else
        return ((te >> 8) & 0x00030003u) | (to & 0x03000300u);
#endif
    }
};

// Byte table for prmt: code c -> bf16 bits of (c - 1): 0 -> 0xBF80 (-1), 1 -> 0x0000, 2 -> 0x3F80 (+1).
// Bytes [0..5] = 80 BF 00 00 80 3F: the low byte of code c at index 2c, the high byte at 2c + 1.
constexpr uint32_t kPtq1BfLo = 0x0000BF80u;
constexpr uint32_t kPtq1BfHi = 0x00003F80u;

PTQ1_HD uint32_t ptq1_prmt(uint32_t lo, uint32_t hi, uint32_t sel) {
#if defined(__CUDA_ARCH__)
    return __byte_perm(lo, hi, sel);
#else
    uint8_t b[8];
    for (int i = 0; i < 4; ++i) { b[i] = (lo >> (8 * i)) & 0xFF; b[4 + i] = (hi >> (8 * i)) & 0xFF; }
    uint32_t r = 0;
    for (int i = 0; i < 4; ++i) r |= uint32_t(b[(sel >> (4 * i)) & 7]) << (8 * i);
    return r;
#endif
}

// Codes in byte lanes 0 and 1 of d (bits 0..1 and 8..9) -> packed bf16x2 of (c0 - 1, c1 - 1).
PTQ1_HD uint32_t ptq1_bf16x2(uint32_t d) {
    return ptq1_prmt(kPtq1BfLo, kPtq1BfHi, (d & 0x0303u) * 0x22u + 0x1010u);
}
