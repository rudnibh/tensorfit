# TensorFit Research Methodology

## Design Principles

1. **Empirical over analytical assumptions:** Candidate hardware alignment rules (multiples of 8, 16, 32, 64, 128) are evaluated via repeated measurements on the target device rather than asserted as universal laws.
2. **Isolation & randomization:** Benchmarks run sequentially in an isolated worker subprocess with randomized configuration order to reduce cache-warming, thermal drift, and background-interference bias.
3. **Timing discipline:**
   - CPU measurements run under `torch.inference_mode()` with fixed `torch.set_num_threads(...)`, warm-up iterations, and `time.perf_counter_ns()`.
   - GPU measurements record `torch.cuda.Event` timings (kernel time) separately from wall-clock synchronized end-to-end times and host-to-device copy overhead.
   - Compilation and initialization times (`torch.compile`, ONNX export/session creation) are recorded separately from steady-state inference.
4. **Statistical rigor:** Every configuration stores raw individual timing samples alongside median, mean, min, max, P95, P99, standard deviation, IQR, and non-parametric 95% bootstrap confidence intervals for the median. Pairwise comparisons report Cohen's *d* and two-sided Mann–Whitney *U* tests.
5. **Leak-free ML evaluation:** Repeated samples and identical configuration hashes are strictly grouped inside the same train/test partition. Separate splits test unseen tensor dimensions (`(N, K)` grouping), unseen operator families, and cross-hardware generalization (reported unavailable when only one hardware device is measured).
6. **Honest provenance:** Analytical estimates (FLOPs, activation bytes, arithmetic intensity) are explicitly distinguished from measured values (tensor shapes, strides, latencies, numerical error vs FP64/FP32 reference).
