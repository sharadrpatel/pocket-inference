// The inner loops. Nearly all of the running time is spent in the three dot products here.
#pragma once
#include "pool.hpp"

#include <cstddef>
#include <cstdint>
#include <vector>

namespace pocket {

enum class DType : uint32_t { F32 = 0, Q8 = 1, Q4 = 2 };

// Weights are quantized in blocks of 32 that share one scale, so a single large weight
// only costs precision for its 31 neighbours and not for the whole row.
constexpr int kBlock = 32;
struct Q8Block {
    float scale;
    int8_t q[kBlock]; // weight = scale * q
};
struct Q4Block {
    float scale;
    uint8_t q[kBlock / 2]; // low nibble: weights 0-15, high nibble: 16-31; weight = scale * (nibble - 8)
};
static_assert(sizeof(Q8Block) == 36 && sizeof(Q4Block) == 20);

struct Matrix {
    DType type;
    int rows, cols;
    const void* data;
    size_t row_bytes() const;
};

// Turns the hand-written vector code off, to measure what it is worth.
void set_simd(bool on);
const char* simd_name();

float dot(const float* a, const float* b, int n);
void add_scaled(float* y, const float* x, float a, int n); // y += a * x
void quantize(const float* x, Q8Block* out, int n);

// out = m * x. `scratch` holds the quantized copy of x when m is quantized.
void matvec(float* out, const Matrix& m, const float* x, std::vector<Q8Block>& scratch, Pool& pool);

// Expands one row back to floats. Used to look up token embeddings.
void read_row(const Matrix& m, int row, float* out);

} // namespace pocket
