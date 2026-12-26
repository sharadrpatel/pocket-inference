// The vector code must agree with the plain loops, on whichever CPU this is built for.
#include "../src/kernels.hpp"

#include <cmath>
#include <cstdio>
#include <random>

using namespace pocket;

static int failures = 0;
static void check(bool ok, const char* what) {
    printf("%s  %s\n", ok ? "ok  " : "FAIL", what);
    failures += !ok;
}

int main() {
    std::mt19937 rng(7);
    std::normal_distribution<float> normal;
    const int rows = 37, cols = 576; // an uneven row count, so threads get unequal shares
    std::vector<float> w(rows * cols), x(cols);
    for (float& v : w) v = normal(rng);
    for (float& v : x) v = normal(rng);
    x[5] = 40; // one outlier, as real activations have

    std::vector<Q8Block> q8(rows * cols / kBlock), scratch;
    for (int r = 0; r < rows; ++r) quantize(&w[r * cols], &q8[r * cols / kBlock], cols);
    std::vector<Q4Block> q4(q8.size());
    for (size_t b = 0; b < q4.size(); ++b) {
        q4[b].scale = 0.1f;
        for (auto& byte : q4[b].q) byte = static_cast<uint8_t>(rng()); // includes the extreme nibbles 0 and 15
    }
    // Largest possible products, to catch integer overflow.
    for (int i = 0; i < kBlock; ++i) q8[0].q[i] = i % 2 ? 127 : -127;

    printf("vector code: %s\n", simd_name());
    Pool one(1), three(3);
    const Matrix f{DType::F32, rows, cols, w.data()}, m8{DType::Q8, rows, cols, q8.data()},
        m4{DType::Q4, rows, cols, q4.data()};
    for (auto [m, name] : {std::pair{f, "f32 vector matches plain"}, {m8, "q8 vector matches plain"},
                           {m4, "q4 vector matches plain"}}) {
        std::vector<float> plain(rows), fast(rows), threaded(rows);
        set_simd(false);
        matvec(plain.data(), m, x.data(), scratch, one);
        set_simd(true);
        matvec(fast.data(), m, x.data(), scratch, one);
        matvec(threaded.data(), m, x.data(), scratch, three);
        bool close = true;
        for (int r = 0; r < rows; ++r) close &= std::fabs(plain[r] - fast[r]) < 1e-3f * (1 + std::fabs(plain[r]));
        check(close, name);
        check(fast == threaded, "  and threads do not change it");
    }

    std::vector<float> row(cols);
    read_row(m8, 1, row.data());
    double err = 0;
    for (int i = 0; i < cols; ++i) err = std::max<double>(err, std::fabs(row[i] - w[cols + i]));
    check(err < 0.03, "q8 round trip keeps weights within half a step");

    std::vector<float> a(19, 1.0f), b(19, 2.0f);
    add_scaled(a.data(), b.data(), 3.0f, 19);
    check(a[0] == 7 && a[18] == 7 && dot(a.data(), b.data(), 19) == 19 * 14, "lengths that are not a multiple of 8");

    printf(failures ? "\n%d failed\n" : "\nall passed\n", failures);
    return failures != 0;
}
