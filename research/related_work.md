# Related Work (Verified References Only)

The following established works inform TensorFit's methodology and position in ML systems research:

1. **Roofline Performance Modeling:** Williams, S., Waterman, A., & Patterson, D. (2009). *Roofline: An insightful visual performance model for multicore architectures.* Communications of the ACM, 52(4), 65–76.
2. **Hardware-Aware Neural Architecture Search:**
   - Tan, M., et al. (2019). *MnasNet: Platform-aware neural architecture search for mobile.* CVPR.
   - Cai, H., Zhu, L., & Han, S. (2019). *ProxylessNAS: Direct neural architecture search on target task and hardware.* ICLR.
   - Wu, B., et al. (2019). *FBNet: Hardware-aware efficient ConvNet design via differentiable neural architecture search.* CVPR.
3. **Structured Pruning & Latency Realism:**
   - Liu, Z., Sun, M., Zhou, T., Huang, G., & Darrell, T. (2019). *Rethinking the value of network pruning.* ICLR.
   - Blalock, D., Ortiz, J. J. G., Frankle, J., & Guttag, J. (2020). *What is the state of neural network pruning?* MLSys.
4. **Latency Prediction & Performance Databases:**
   - Dudziak, Ł., et al. (2020). *BRP-NAS: Prediction-based NAS using GCNs.* NeurIPS.
   - Zhang, L. L., et al. (2021). *nn-Meter: Towards accurate latency prediction of deep-learning model on diverse edge devices.* MobiSys.
5. **Efficient Inference & Hardware Alignment:**
   - Jouppi, N. P., et al. (2017). *In-datacenter performance analysis of a tensor processing unit.* ISCA.
   - NVIDIA Deep Learning Performance Guide (Tensor Core / matrix dimension alignment documentation for FP16/BF16 GEMMs).
6. **Hardware-Aware Attention / Memory Hierarchy:**
   - Dao, T., Fu, D. Y., Ermon, S., Rudra, A., & Ré, C. (2022). *FlashAttention: Fast and memory-efficient exact attention with IO-awareness.* NeurIPS.

## How TensorFit Differs

- Rather than focusing purely on NAS search spaces or black-box mobile predictors, TensorFit combines **micro-architectural boundary sweeps**, **statistical performance-inversion detection with bootstrap CIs**, **leak-free predictor generalization & feature ablation**, **optional native C++/CUDA reference baselines**, and an **interactive reproducible research platform** runnable locally on CPU-only or single-GPU laptops.
- Novelty claims remain intentionally deferred pending comprehensive multi-hardware evaluation and systematic literature review.
