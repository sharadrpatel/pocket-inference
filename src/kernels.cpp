#include "kernels.hpp"

#include <algorithm>
#include <cmath>

#if defined(__AVX2__) && defined(__FMA__)
#define POCKET_AVX2 1
#include <immintrin.h>
#elif defined(__ARM_NEON)
#define POCKET_NEON 1
#include <arm_neon.h>
#endif

namespace pocket {
namespace {

bool g_simd = true;

// ---------------------------------------------------------------- plain C++

float dot_plain(const float* a, const float* b, int n) {
    float s = 0;
    for (int i = 0; i < n; ++i) s += a[i] * b[i];
    return s;
}

float dot_q8_plain(const Q8Block* w, const Q8Block* x, int blocks) {
    float s = 0;
    for (int b = 0; b < blocks; ++b) {
        int32_t acc = 0;
        for (int i = 0; i < kBlock; ++i) acc += int32_t(w[b].q[i]) * x[b].q[i];
        s += static_cast<float>(acc) * w[b].scale * x[b].scale;
    }
    return s;
}

float dot_q4_plain(const Q4Block* w, const Q8Block* x, int blocks) {
    float s = 0;
    for (int b = 0; b < blocks; ++b) {
        int32_t acc = 0;
        for (int i = 0; i < kBlock / 2; ++i) {
            acc += ((w[b].q[i] & 15) - 8) * x[b].q[i];
            acc += ((w[b].q[i] >> 4) - 8) * x[b].q[i + kBlock / 2];
        }
        s += static_cast<float>(acc) * w[b].scale * x[b].scale;
    }
    return s;
}

// ---------------------------------------------------------------- x86

#if POCKET_AVX2
float sum(__m256 v) {
    __m128 lo = _mm_add_ps(_mm256_castps256_ps128(v), _mm256_extractf128_ps(v, 1));
    lo = _mm_add_ps(lo, _mm_movehl_ps(lo, lo));
    return _mm_cvtss_f32(_mm_add_ss(lo, _mm_movehdup_ps(lo)));
}

float dot_simd(const float* a, const float* b, int n) {
    // Four accumulators, because one fused multiply-add takes about 4 cycles to finish
    // but the CPU can start new ones every cycle.
    __m256 s0 = _mm256_setzero_ps(), s1 = s0, s2 = s0, s3 = s0;
    int i = 0;
    for (; i + 32 <= n; i += 32) {
        s0 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i), _mm256_loadu_ps(b + i), s0);
        s1 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i + 8), _mm256_loadu_ps(b + i + 8), s1);
        s2 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i + 16), _mm256_loadu_ps(b + i + 16), s2);
        s3 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i + 24), _mm256_loadu_ps(b + i + 24), s3);
    }
    for (; i + 8 <= n; i += 8) s0 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i), _mm256_loadu_ps(b + i), s0);
    const float total = sum(_mm256_add_ps(_mm256_add_ps(s0, s1), _mm256_add_ps(s2, s3)));
    return total + dot_plain(a + i, b + i, n - i);
}

// Sums 32 int8*int8 products into 8 int32 lanes. AVX2 only multiplies unsigned by signed
// bytes, so move w's sign onto x. No overflow: 2 * 127 * 127 fits in int16.
__m256 dot_block(__m256i w, __m256i x) {
    const __m256i pairs = _mm256_maddubs_epi16(_mm256_sign_epi8(w, w), _mm256_sign_epi8(x, w));
    return _mm256_cvtepi32_ps(_mm256_madd_epi16(pairs, _mm256_set1_epi16(1)));
}

float dot_q8_simd(const Q8Block* w, const Q8Block* x, int blocks) {
    __m256 s = _mm256_setzero_ps();
    for (int b = 0; b < blocks; ++b) {
        const __m256i wv = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(w[b].q));
        const __m256i xv = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(x[b].q));
        s = _mm256_fmadd_ps(_mm256_set1_ps(w[b].scale * x[b].scale), dot_block(wv, xv), s);
    }
    return sum(s);
}

float dot_q4_simd(const Q4Block* w, const Q8Block* x, int blocks) {
    __m256 s = _mm256_setzero_ps();
    const __m256i low = _mm256_set1_epi8(15), eight = _mm256_set1_epi8(8);
    for (int b = 0; b < blocks; ++b) {
        const __m128i packed = _mm_loadu_si128(reinterpret_cast<const __m128i*>(w[b].q));
        __m256i wv = _mm256_set_m128i(_mm_srli_epi16(packed, 4), packed);
        wv = _mm256_sub_epi8(_mm256_and_si256(wv, low), eight);
        const __m256i xv = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(x[b].q));
        s = _mm256_fmadd_ps(_mm256_set1_ps(w[b].scale * x[b].scale), dot_block(wv, xv), s);
    }
    return sum(s);
}

void add_scaled_simd(float* y, const float* x, float a, int n) {
    const __m256 av = _mm256_set1_ps(a);
    int i = 0;
    for (; i + 8 <= n; i += 8)
        _mm256_storeu_ps(y + i, _mm256_fmadd_ps(av, _mm256_loadu_ps(x + i), _mm256_loadu_ps(y + i)));
    for (; i < n; ++i) y[i] += a * x[i];
}

// ---------------------------------------------------------------- ARM (Apple silicon)

#elif POCKET_NEON
float dot_simd(const float* a, const float* b, int n) {
    float32x4_t s0 = vdupq_n_f32(0), s1 = s0, s2 = s0, s3 = s0;
    int i = 0;
    for (; i + 16 <= n; i += 16) {
        s0 = vfmaq_f32(s0, vld1q_f32(a + i), vld1q_f32(b + i));
        s1 = vfmaq_f32(s1, vld1q_f32(a + i + 4), vld1q_f32(b + i + 4));
        s2 = vfmaq_f32(s2, vld1q_f32(a + i + 8), vld1q_f32(b + i + 8));
        s3 = vfmaq_f32(s3, vld1q_f32(a + i + 12), vld1q_f32(b + i + 12));
    }
    return vaddvq_f32(vaddq_f32(vaddq_f32(s0, s1), vaddq_f32(s2, s3))) + dot_plain(a + i, b + i, n - i);
}

int32x4_t dot_16(int32x4_t acc, int8x16_t w, int8x16_t x) {
#if defined(__ARM_FEATURE_DOTPROD)
    return vdotq_s32(acc, w, x); // one instruction on every M-series chip
#else
    acc = vpadalq_s16(acc, vmull_s8(vget_low_s8(w), vget_low_s8(x)));
    return vpadalq_s16(acc, vmull_s8(vget_high_s8(w), vget_high_s8(x)));
#endif
}

float dot_q8_simd(const Q8Block* w, const Q8Block* x, int blocks) {
    float32x4_t s = vdupq_n_f32(0);
    for (int b = 0; b < blocks; ++b) {
        int32x4_t acc = dot_16(vdupq_n_s32(0), vld1q_s8(w[b].q), vld1q_s8(x[b].q));
        acc = dot_16(acc, vld1q_s8(w[b].q + 16), vld1q_s8(x[b].q + 16));
        s = vfmaq_n_f32(s, vcvtq_f32_s32(acc), w[b].scale * x[b].scale);
    }
    return vaddvq_f32(s);
}

float dot_q4_simd(const Q4Block* w, const Q8Block* x, int blocks) {
    float32x4_t s = vdupq_n_f32(0);
    const int8x16_t eight = vdupq_n_s8(8);
    for (int b = 0; b < blocks; ++b) {
        const uint8x16_t packed = vld1q_u8(w[b].q);
        const int8x16_t lo = vsubq_s8(vreinterpretq_s8_u8(vandq_u8(packed, vdupq_n_u8(15))), eight);
        const int8x16_t hi = vsubq_s8(vreinterpretq_s8_u8(vshrq_n_u8(packed, 4)), eight);
        int32x4_t acc = dot_16(vdupq_n_s32(0), lo, vld1q_s8(x[b].q));
        acc = dot_16(acc, hi, vld1q_s8(x[b].q + 16));
        s = vfmaq_n_f32(s, vcvtq_f32_s32(acc), w[b].scale * x[b].scale);
    }
    return vaddvq_f32(s);
}

void add_scaled_simd(float* y, const float* x, float a, int n) {
    int i = 0;
    for (; i + 4 <= n; i += 4) vst1q_f32(y + i, vfmaq_n_f32(vld1q_f32(y + i), vld1q_f32(x + i), a));
    for (; i < n; ++i) y[i] += a * x[i];
}
#endif

#if POCKET_AVX2 || POCKET_NEON
#define PICK(name) (g_simd ? name##_simd : name##_plain)
#else
#define PICK(name) name##_plain
#endif

} // namespace

void set_simd(bool on) { g_simd = on; }

const char* simd_name() {
#if POCKET_AVX2
    return g_simd ? "AVX2" : "off";
#elif POCKET_NEON && defined(__ARM_FEATURE_DOTPROD)
    return g_simd ? "NEON+dotprod" : "off";
#elif POCKET_NEON
    return g_simd ? "NEON" : "off";
#else
    return "unavailable";
#endif
}

size_t Matrix::row_bytes() const {
    switch (type) {
    case DType::F32: return size_t(cols) * sizeof(float);
    case DType::Q8: return size_t(cols / kBlock) * sizeof(Q8Block);
    default: return size_t(cols / kBlock) * sizeof(Q4Block);
    }
}

float dot(const float* a, const float* b, int n) { return PICK(dot)(a, b, n); }

void add_scaled(float* y, const float* x, float a, int n) {
#if POCKET_AVX2 || POCKET_NEON
    if (g_simd) return add_scaled_simd(y, x, a, n);
#endif
    for (int i = 0; i < n; ++i) y[i] += a * x[i];
}

void quantize(const float* x, Q8Block* out, int n) {
    for (int b = 0; b < n / kBlock; ++b, x += kBlock) {
        float peak = 0;
        for (int i = 0; i < kBlock; ++i) peak = std::max(peak, std::fabs(x[i]));
        const float scale = peak / 127.0f, inv = peak > 0 ? 1.0f / scale : 0.0f;
        out[b].scale = scale;
        for (int i = 0; i < kBlock; ++i) out[b].q[i] = static_cast<int8_t>(std::lrintf(x[i] * inv));
    }
}

void matvec(float* out, const Matrix& m, const float* x, std::vector<Q8Block>& scratch, Pool& pool) {
    const char* base = static_cast<const char*>(m.data);
    const size_t stride = m.row_bytes();
    if (m.type == DType::F32) {
        pool.ranges(m.rows, [&](int begin, int end) {
            for (int r = begin; r < end; ++r)
                out[r] = PICK(dot)(reinterpret_cast<const float*>(base + r * stride), x, m.cols);
        });
        return;
    }
    const int blocks = m.cols / kBlock;
    if (scratch.size() < size_t(blocks)) scratch.resize(blocks);
    quantize(x, scratch.data(), m.cols);
    const Q8Block* xq = scratch.data();
    pool.ranges(m.rows, [&](int begin, int end) {
        if (m.type == DType::Q8)
            for (int r = begin; r < end; ++r)
                out[r] = PICK(dot_q8)(reinterpret_cast<const Q8Block*>(base + r * stride), xq, blocks);
        else
            for (int r = begin; r < end; ++r)
                out[r] = PICK(dot_q4)(reinterpret_cast<const Q4Block*>(base + r * stride), xq, blocks);
    });
}

void read_row(const Matrix& m, int row, float* out) {
    const char* p = static_cast<const char*>(m.data) + size_t(row) * m.row_bytes();
    if (m.type == DType::F32) {
        std::copy_n(reinterpret_cast<const float*>(p), m.cols, out);
    } else if (m.type == DType::Q8) {
        const auto* b = reinterpret_cast<const Q8Block*>(p);
        for (int i = 0; i < m.cols; ++i) out[i] = b[i / kBlock].scale * b[i / kBlock].q[i % kBlock];
    } else {
        const auto* b = reinterpret_cast<const Q4Block*>(p);
        for (int i = 0; i < m.cols; ++i) {
            const int j = i % kBlock;
            const uint8_t byte = b[i / kBlock].q[j % 16];
            out[i] = b[i / kBlock].scale * ((j < 16 ? byte & 15 : byte >> 4) - 8);
        }
    }
}

} // namespace pocket
