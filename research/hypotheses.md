# Research Hypotheses

TensorFit treats all ten questions below as empirical hypotheses to investigate, never predetermined conclusions:

- **H1:** Certain aligned layer widths (e.g., 512) may execute faster than strictly smaller unaligned widths (e.g., 497) on some backends and batch sizes.
- **H2:** Tensor dimensions interact nonlinearly with GEMM/linear execution latency near SIMD, cache-line, and tile boundaries.
- **H3:** Non-contiguous tensor layouts introduce measurable latency overhead relative to contiguous layouts via strided reads or implicit copies.
- **H4:** Parameter count and FLOPs alone do not reliably rank execution latency across operators, batch sizes, and dimension boundaries.
- **H5:** Batch size and numerical precision (FP32, FP16, BF16, INT8) shift the regime between memory-bandwidth-bound and compute-bound execution, altering optimal dimensions.
- **H6:** Optimal tensor dimensions and alignment cliffs differ between CPU BLAS/SIMD backends and GPU CUDA/cuBLAS/Tensor Core backends.
- **H7:** ML latency predictors incorporating alignment, layout, and hardware descriptors outperform parameter-only and FLOP-only regressions.
- **H8:** Predictor accuracy degrades under distribution shifts (unseen dimensions, unseen architecture families, unseen hardware) relative to random grouped splits.
- **H9:** Hardware-aware reshaping or aligned pruning can reduce measured latency without disproportionate loss in accuracy when paired with retraining.
- **H10:** Conventional unaligned structured pruning may yield smaller speedups (or occasional regressions) than expected compared with hardware-aligned channel/width targets.
