#include <cuda_runtime.h>
#include <cublas_v2.h>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <iostream>
#include <vector>

#define CUDA_CHECK(call) do { \
    cudaError_t err = call; \
    if (err != cudaSuccess) { \
        fprintf(stderr, "CUDA error at %s:%d: %s\n", __FILE__, __LINE__, cudaGetErrorString(err)); \
        return 1; \
    } \
} while(0)

__global__ void matmul_naive_kernel(const float* A, const float* B, float* C, int M, int N, int K) {
    int row = blockIdx.y * blockDim.y + threadIdx.y;
    int col = blockIdx.x * blockDim.x + threadIdx.x;
    if (row < M && col < N) {
        float acc = 0.0f;
        for (int p = 0; p < K; ++p) {
            acc += A[row * K + p] * B[p * N + col];
        }
        C[row * N + col] = acc;
    }
}

template <int TILE>
__global__ void matmul_tiled_kernel(const float* A, const float* B, float* C, int M, int N, int K) {
    __shared__ float As[TILE][TILE];
    __shared__ float Bs[TILE][TILE];
    int row = blockIdx.y * TILE + threadIdx.y;
    int col = blockIdx.x * TILE + threadIdx.x;
    float acc = 0.0f;
    for (int t = 0; t < (K + TILE - 1) / TILE; ++t) {
        int a_col = t * TILE + threadIdx.x;
        int b_row = t * TILE + threadIdx.y;
        As[threadIdx.y][threadIdx.x] = (row < M && a_col < K) ? A[row * K + a_col] : 0.0f;
        Bs[threadIdx.y][threadIdx.x] = (b_row < K && col < N) ? B[b_row * N + col] : 0.0f;
        __syncthreads();
        for (int p = 0; p < TILE; ++p) {
            acc += As[threadIdx.y][p] * Bs[p][threadIdx.x];
        }
        __syncthreads();
    }
    if (row < M && col < N) {
        C[row * N + col] = acc;
    }
}

int main(int argc, char** argv) {
    int M = (argc >= 2) ? std::atoi(argv[1]) : 512;
    int N = (argc >= 3) ? std::atoi(argv[2]) : 512;
    int K = (argc >= 4) ? std::atoi(argv[3]) : 512;
    const int iters = (argc >= 5) ? std::atoi(argv[4]) : 30;

    std::vector<float> hA(M * K, 0.1f), hB(K * N, 0.1f), hC(M * N, 0.0f);
    float *dA = nullptr, *dB = nullptr, *dC = nullptr;
    CUDA_CHECK(cudaMalloc(&dA, M * K * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&dB, K * N * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&dC, M * N * sizeof(float)));
    CUDA_CHECK(cudaMemcpy(dA, hA.data(), M * K * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(dB, hB.data(), K * N * sizeof(float), cudaMemcpyHostToDevice));

    constexpr int TILE = 16;
    dim3 block(TILE, TILE);
    dim3 grid((N + TILE - 1) / TILE, (M + TILE - 1) / TILE);
    cudaEvent_t start, stop;
    CUDA_CHECK(cudaEventCreate(&start));
    CUDA_CHECK(cudaEventCreate(&stop));

    auto time_kernel = [&](auto fn) -> float {
        for (int w = 0; w < 5; ++w) fn();
        cudaDeviceSynchronize();
        cudaEventRecord(start);
        for (int i = 0; i < iters; ++i) fn();
        cudaEventRecord(stop);
        cudaEventSynchronize(stop);
        float ms = 0.0f;
        cudaEventElapsedTime(&ms, start, stop);
        return ms / iters;
    };

    float naive_ms = time_kernel([&]() { matmul_naive_kernel<<<grid, block>>>(dA, dB, dC, M, N, K); });
    float tiled_ms = time_kernel([&]() { matmul_tiled_kernel<TILE><<<grid, block>>>(dA, dB, dC, M, N, K); });

    cublasHandle_t handle;
    cublasCreate(&handle);
    const float alpha = 1.0f, beta = 0.0f;
    // Row-major C = A * B via col-major C^T = B^T * A^T
    float cublas_ms = time_kernel([&]() {
        cublasSgemm(handle, CUBLAS_OP_N, CUBLAS_OP_N, N, M, K, &alpha, dB, N, dA, K, &beta, dC, N);
    });
    cublasDestroy(handle);

    std::cout << "{\"m\":" << M << ",\"n\":" << N << ",\"k\":" << K
              << ",\"naive_ms\":" << naive_ms
              << ",\"tiled_16_ms\":" << tiled_ms
              << ",\"cublas_ms\":" << cublas_ms << "}\n";

    cudaEventDestroy(start);
    cudaEventDestroy(stop);
    cudaFree(dA);
    cudaFree(dB);
    cudaFree(dC);
    return 0;
}
