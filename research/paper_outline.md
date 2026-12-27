# Hardware-Aware Neural Network Reshaping Through Empirical Latency Prediction

*Working paper outline — experimental result tables remain intentionally incomplete until full multi-hardware sweeps are archived.*

## 1. Abstract
(To be completed after full cross-device experiments.)

## 2. Introduction
- Motivating observation: parameter count and FLOPs frequently disagree with measured inference latency.
- Core question: *When and why can a larger neural network layer execute faster than a smaller one?*

## 3. Research Motivation
- Deployment decisions routinely rely on FLOPs/parameter heuristics.
- Alignment boundaries, SIMD vector widths, memory strides, and kernel dispatch thresholds introduce non-monotonic latency cliffs.

## 4. Related Work
- Roofline modeling (Williams et al., 2009)
- Hardware-aware NAS (MnasNet, ProxylessNAS, FBNet)
- Neural pruning realities (Liu et al., 2019; Blalock et al., 2020)
- Latency prediction (BRP-NAS, nn-Meter)
- IO-aware kernels and Tensor Core alignment (FlashAttention; NVIDIA Performance Guide)

## 5. Experimental Methodology
- Isolated worker execution, randomized sweep order, warmup, fixed thread settings.
- Non-parametric median + bootstrap 95% CI, Mann–Whitney U, Cohen's *d*.
- Performance inversion formalization (`params_larger > params_smaller` AND `flops_larger > flops_smaller` AND `latency_larger < latency_smaller`).

## 6. Benchmarking Framework
- Modular Python/PyTorch engine, optional native C++ (naive, ikj, blocked, OpenMP, CBLAS) and CUDA (naive, tiled, cuBLAS) baselines.
- Full SQLAlchemy provenance tracking (hardware fingerprint, software versions, git commit, raw timing samples).

## 7. Latency Prediction Methodology
- Feature groups: shape, complexity, alignment remainders/padding waste, layout/strides, hardware descriptors, precision, operator, backend.
- Baselines: parameter regression, FLOP regression, model-size regression, linear FLOP roofline fit.
- Leak-free evaluation: config-hash grouping, unseen `(N, K)` splits, held-out operator families, cross-hardware splits.

## 8. Hardware-Aware Optimization
- Dependency-preserving candidate generation (residual channels, attention heads).
- Pareto frontier across `(latency, params)` with explicit predicted vs empirically validated status.
- Structured pruning vs hardware-aware reshaping (Experiment G).

## 9. Experimental Results
- *Pending full multi-device runs:*
  - Exp A: Alignment Cliff
  - Exp B: Performance Inversion Frequency & Magnitude
  - Exp C: Batch Size Sensitivity
  - Exp D: Precision Sensitivity (FP32 / FP16 / BF16 / INT8)
  - Exp E: CPU vs GPU Crossovers
  - Exp I: Eager vs `torch.compile` vs ONNX Runtime

## 10. Ablation Studies
- *Pending full dataset:* Exp H feature-group ablation (removing alignment, hardware, layout, FLOPs/params, precision).

## 11. Generalization Analysis
- *Pending multi-hardware collection:* degradation from grouped-random to unseen dimensions, unseen families, and unseen devices.

## 12. Limitations
- DVFS/thermal throttling, OS noise, opaque BLAS/cuBLAS heuristics, lack of energy metering, single-host scope.

## 13. Conclusion
(To be written strictly from verified measurements.)

## 14. References
See [related_work.md](./related_work.md).
