#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <iomanip>
#include <iostream>
#include <numeric>
#include <random>
#include <string>
#include <vector>

#ifdef _OPENMP
#include <omp.h>
#endif

#ifdef TENSORFIT_HAS_BLAS
#include <cblas.h>
#endif

namespace {

using Clock = std::chrono::steady_clock;

struct BenchResult {
    std::string impl;
    int m;
    int n;
    int k;
    int iters;
    double median_ms;
    double min_ms;
    double mean_ms;
    double effective_gflops;
    double max_abs_err;
};

double compute_median(std::vector<double> vals) {
    std::sort(vals.begin(), vals.end());
    size_t n = vals.size();
    if (n == 0) return 0.0;
    if (n % 2 == 1) return vals[n / 2];
    return 0.5 * (vals[n / 2 - 1] + vals[n / 2]);
}

void matmul_naive(const float* A, const float* B, float* C, int M, int N, int K) {
    for (int i = 0; i < M; ++i) {
        for (int j = 0; j < N; ++j) {
            float acc = 0.0f;
            for (int p = 0; p < K; ++p) {
                acc += A[i * K + p] * B[p * N + j];
            }
            C[i * N + j] = acc;
        }
    }
}

void matmul_ikj(const float* A, const float* B, float* C, int M, int N, int K) {
    std::fill(C, C + static_cast<size_t>(M) * N, 0.0f);
    for (int i = 0; i < M; ++i) {
        for (int p = 0; p < K; ++p) {
            const float a = A[i * K + p];
            const float* b_row = B + p * N;
            float* c_row = C + i * N;
            for (int j = 0; j < N; ++j) {
                c_row[j] += a * b_row[j];
            }
        }
    }
}

void matmul_blocked(const float* A, const float* B, float* C, int M, int N, int K, int BS = 32) {
    std::fill(C, C + static_cast<size_t>(M) * N, 0.0f);
    for (int ii = 0; ii < M; ii += BS) {
        const int i_end = std::min(ii + BS, M);
        for (int pp = 0; pp < K; pp += BS) {
            const int p_end = std::min(pp + BS, K);
            for (int jj = 0; jj < N; jj += BS) {
                const int j_end = std::min(jj + BS, N);
                for (int i = ii; i < i_end; ++i) {
                    for (int p = pp; p < p_end; ++p) {
                        const float a = A[i * K + p];
                        const float* b_row = B + p * N;
                        float* c_row = C + i * N;
                        for (int j = jj; j < j_end; ++j) {
                            c_row[j] += a * b_row[j];
                        }
                    }
                }
            }
        }
    }
}

#ifdef _OPENMP
void matmul_blocked_omp(const float* A, const float* B, float* C, int M, int N, int K, int BS = 32) {
    std::fill(C, C + static_cast<size_t>(M) * N, 0.0f);
    #pragma omp parallel for schedule(static)
    for (int ii = 0; ii < M; ii += BS) {
        const int i_end = std::min(ii + BS, M);
        for (int pp = 0; pp < K; pp += BS) {
            const int p_end = std::min(pp + BS, K);
            for (int jj = 0; jj < N; jj += BS) {
                const int j_end = std::min(jj + BS, N);
                for (int i = ii; i < i_end; ++i) {
                    for (int p = pp; p < p_end; ++p) {
                        const float a = A[i * K + p];
                        const float* b_row = B + p * N;
                        float* c_row = C + i * N;
                        for (int j = jj; j < j_end; ++j) {
                            c_row[j] += a * b_row[j];
                        }
                    }
                }
            }
        }
    }
}
#endif

double max_abs_diff(const std::vector<float>& x, const std::vector<float>& y) {
    double err = 0.0;
    for (size_t i = 0; i < x.size(); ++i) {
        err = std::max(err, static_cast<double>(std::fabs(x[i] - y[i])));
    }
    return err;
}

template <typename Fn>
BenchResult run_bench(
    const std::string& name,
    Fn fn,
    const std::vector<float>& ref,
    std::vector<float>& C,
    int M, int N, int K, int warmup, int iters
) {
    for (int w = 0; w < warmup; ++w) {
        fn();
    }
    std::vector<double> samples;
    samples.reserve(iters);
    for (int t = 0; t < iters; ++t) {
        auto t0 = Clock::now();
        fn();
        auto t1 = Clock::now();
        samples.push_back(std::chrono::duration<double, std::milli>(t1 - t0).count());
    }
    const double med = compute_median(samples);
    const double mn = *std::min_element(samples.begin(), samples.end());
    const double avg = std::accumulate(samples.begin(), samples.end(), 0.0) / samples.size();
    const double flops = 2.0 * static_cast<double>(M) * static_cast<double>(N) * static_cast<double>(K);
    const double gflops = (med > 0.0) ? (flops / (med * 1e-3) / 1e9) : 0.0;
    const double err = max_abs_diff(C, ref);
    return BenchResult{name, M, N, K, iters, med, mn, avg, gflops, err};
}

}  // namespace

int main(int argc, char** argv) {
    int M = 256, N = 256, K = 256, warmup = 3, iters = 10;
    if (argc >= 2) M = std::atoi(argv[1]);
    if (argc >= 3) N = std::atoi(argv[2]);
    if (argc >= 4) K = std::atoi(argv[3]);
    if (argc >= 5) iters = std::atoi(argv[4]);

    std::mt19937 rng(42);
    std::uniform_real_distribution<float> dist(-0.2f, 0.2f);
    std::vector<float> A(static_cast<size_t>(M) * K);
    std::vector<float> B(static_cast<size_t>(K) * N);
    std::vector<float> C(static_cast<size_t>(M) * N);
    std::vector<float> ref(static_cast<size_t>(M) * N);
    for (auto& v : A) v = dist(rng);
    for (auto& v : B) v = dist(rng);

    // Reference output using ikj loop
    matmul_ikj(A.data(), B.data(), ref.data(), M, N, K);

    std::vector<BenchResult> results;
    if (M <= 512 && N <= 512 && K <= 512) {
        results.push_back(run_bench("naive_ijk", [&]() { matmul_naive(A.data(), B.data(), C.data(), M, N, K); }, ref, C, M, N, K, 1, std::min(iters, 5)));
    }
    results.push_back(run_bench("cache_friendly_ikj", [&]() { matmul_ikj(A.data(), B.data(), C.data(), M, N, K); }, ref, C, M, N, K, warmup, iters));
    results.push_back(run_bench("cache_blocked_32", [&]() { matmul_blocked(A.data(), B.data(), C.data(), M, N, K, 32); }, ref, C, M, N, K, warmup, iters));
#ifdef _OPENMP
    results.push_back(run_bench("blocked_openmp", [&]() { matmul_blocked_omp(A.data(), B.data(), C.data(), M, N, K, 32); }, ref, C, M, N, K, warmup, iters));
#endif
#ifdef TENSORFIT_HAS_BLAS
    results.push_back(run_bench(
        "cblas_sgemm",
        [&]() {
            cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, M, N, K, 1.0f, A.data(), K, B.data(), N, 0.0f, C.data(), N);
        },
        ref, C, M, N, K, warmup, iters
    ));
#endif

    std::cout << "{\n  \"m\": " << M << ", \"n\": " << N << ", \"k\": " << K << ",\n";
    std::cout << "  \"has_openmp\": "
#ifdef _OPENMP
              << "true,\n  \"openmp_max_threads\": " << omp_get_max_threads()
#else
              << "false"
#endif
              << ",\n  \"has_cblas\": "
#ifdef TENSORFIT_HAS_BLAS
              << "true"
#else
              << "false"
#endif
              << ",\n  \"results\": [\n";
    for (size_t i = 0; i < results.size(); ++i) {
        const auto& r = results[i];
        std::cout << std::fixed << std::setprecision(6)
                  << "    {\"impl\": \"" << r.impl << "\", \"median_ms\": " << r.median_ms
                  << ", \"min_ms\": " << r.min_ms << ", \"mean_ms\": " << r.mean_ms
                  << ", \"effective_gflops\": " << std::setprecision(3) << r.effective_gflops
                  << ", \"max_abs_err\": " << std::scientific << r.max_abs_err << "}"
                  << (i + 1 < results.size() ? "," : "") << "\n";
    }
    std::cout << "  ]\n}\n";
    return 0;
}
