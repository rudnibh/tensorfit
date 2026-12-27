cmake_minimum_required(VERSION 3.16)
project(tensorfit_cpp_bench LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

add_executable(matmul_bench matmul_bench.cpp)
target_compile_options(matmul_bench PRIVATE -O3 -march=native -Wall -Wextra)

find_package(OpenMP)
if(OpenMP_CXX_FOUND)
    target_link_libraries(matmul_bench PRIVATE OpenMP::OpenMP_CXX)
    message(STATUS "TensorFit C++ bench: OpenMP enabled")
endif()

find_path(CBLAS_INCLUDE_DIR cblas.h)
find_library(CBLAS_LIB NAMES openblas cblas)
if(CBLAS_INCLUDE_DIR AND CBLAS_LIB)
    target_compile_definitions(matmul_bench PRIVATE TENSORFIT_HAS_BLAS=1)
    target_include_directories(matmul_bench PRIVATE ${CBLAS_INCLUDE_DIR})
    target_link_libraries(matmul_bench PRIVATE ${CBLAS_LIB})
    message(STATUS "TensorFit C++ bench: CBLAS enabled (${CBLAS_LIB})")
endif()
