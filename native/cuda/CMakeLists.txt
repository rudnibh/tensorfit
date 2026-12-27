cmake_minimum_required(VERSION 3.18)
project(tensorfit_cuda_bench LANGUAGES CXX CUDA)

set(CMAKE_CUDA_STANDARD 17)
find_package(CUDAToolkit REQUIRED)

add_executable(matmul_cuda matmul_cuda.cu)
target_link_libraries(matmul_cuda PRIVATE CUDA::cublas CUDA::cudart)
target_compile_options(matmul_cuda PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:-O3>)
