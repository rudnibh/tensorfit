# Known Limitations and Threats to Validity

1. **Thermal throttling and DVFS:** Mobile/laptop CPUs and GPUs dynamically adjust clock frequencies based on power and thermal budgets. Long sweeps may drift over time despite randomized ordering.
2. **OS scheduling & background noise:** Shared or interactive desktop environments introduce jitter, tail latency spikes, and cache eviction from other processes.
3. **Opaque library dispatch:** BLAS (OpenBLAS/oneDNN/MKL) and cuBLAS select internal micro-kernels based on closed heuristics, architecture IDs, and runtime thresholds. TensorFit labels micro-architectural explanations as *possible interpretations*, never confirmed root causes, without hardware performance-counter verification (`perf` / Nsight Compute).
4. **Single-machine evaluation:** Until measurements from multiple distinct CPU/GPU devices are collected, TensorFit cannot claim cross-hardware generalization.
5. **Hook profiling overhead:** Per-layer PyTorch forward-hook timings include Python dispatch and optional GPU synchronization overhead; summing layer latencies does not equal end-to-end latency.
6. **Energy efficiency:** TensorFit does not measure power draw in Joules across inference loops and therefore makes **no energy-efficiency claims**.
7. **Reshaping & accuracy:** Structurally reshaped architectures (e.g., 497 → 512 or 497 → 384) cannot preserve pretrained weights directly and require weight transfer plus fine-tuning or retraining before accuracy claims are valid.
8. **Offline pruning fallback:** When Fashion-MNIST is not cached locally, Experiment G falls back to a clearly labeled synthetic dataset rather than fabricating benchmark scores.
