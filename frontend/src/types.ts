export interface CPUInfo {
  model_name: string | null
  architecture: string
  physical_cores: number | null
  logical_cores: number | null
  instruction_sets: string[]
  total_ram_bytes: number | null
  available_ram_bytes: number | null
  cache_sizes: Record<string, string>
  pytorch_num_threads: number | null
  pytorch_interop_threads: number | null
  blas_backend: string | null
  max_freq_mhz: number | null
  current_freq_mhz: number | null
}

export interface GPUInfo {
  index: number
  name: string | null
  total_memory_bytes: number | null
  free_memory_bytes: number | null
  cuda_available_in_torch: boolean
  compute_capability: string | null
  multiprocessor_count: number | null
  supported_precisions: string[]
  tensor_core_capable: boolean | null
  driver_version: string | null
  cuda_driver_version: string | null
  temperature_c: number | null
  utilization_pct: number | null
  power_draw_w: number | null
  power_limit_w: number | null
  source: string
}

export interface SoftwareInfo {
  os_name: string
  os_release: string
  kernel_version: string
  python_version: string
  numpy_version: string
  pytorch_version: string | null
  torchvision_version: string | null
  onnx_version: string | null
  onnxruntime_version: string | null
  onnxruntime_providers: string[]
  cuda_version: string | null
  cudnn_version: string | null
  triton_version: string | null
  sklearn_version: string | null
  execution_backends: string[]
  git_commit: string | null
  captured_at_utc: string
  quantized_engines: string[]
}

export interface EnvironmentSnapshot {
  cpu: CPUInfo
  gpus: GPUInfo[]
  software: SoftwareInfo
  fingerprint: string
}

export interface BenchmarkRow {
  config_id: number
  config_hash: string
  operation: string
  device: string
  backend: string
  precision: string
  batch_size: number
  m: number
  n: number
  k: number
  contiguous: boolean
  num_threads: number
  status: string
  skip_reason: string | null
  mean_ms: number | null
  median_ms: number | null
  min_ms: number | null
  max_ms: number | null
  p95_ms: number | null
  p99_ms: number | null
  std_ms: number | null
  iqr_ms: number | null
  ci95_low_ms: number | null
  ci95_high_ms: number | null
  throughput_per_s: number | null
  effective_gflops: number | null
  params_count: number | null
  flops_estimate: number | null
  activation_bytes: number | null
  arithmetic_intensity: number | null
  memory_delta_bytes: number | null
  peak_memory_bytes: number | null
  kernel_median_ms: number | null
  h2d_transfer_ms: number | null
  compile_time_ms: number | null
  numerical_max_abs_err: number | null
  numerical_verified: boolean | null
  input_strides: number[]
  output_shape: number[]
}

export interface ExperimentSummary {
  id: number
  name: string
  experiment_type: string
  preset: string | null
  hypothesis?: string | null
  description?: string | null
  status: string
  progress: number
  completed_configs: number
  total_configs: number
  inversions_count?: number
  max_inversion_speedup?: number | null
  summary?: Record<string, unknown>
  created_at: string | null
  completed_at?: string | null
}

export interface SystemOverview {
  environment: EnvironmentSnapshot
  database_backend: string
  active_benchmark_experiment_id: number | null
  stats: {
    total_experiments: number
    completed_experiments: number
    benchmark_configs_tested: number
    observed_inversions: number
    ci_separated_inversions: number
    best_validated_speedup: number | null
    latest_predictor_r2: number | null
    latest_predictor_mdape_pct: number | null
  }
  recent_experiments: ExperimentSummary[]
  presets: string[]
}

export interface LayerProfileItem {
  layer_index: number
  layer_name: string
  layer_type: string
  input_shape: number[]
  output_shape: number[]
  weight_shape: number[]
  strides: number[]
  contiguous: boolean
  dtype: string
  params_count: number
  estimated_flops: number
  activation_bytes: number
  arithmetic_intensity: number | null
  measured_latency_ms?: number | null
  latency_pct?: number | null
  bottleneck_hint?: string | null
  alignment_flags: {
    inner_dim?: number
    mult_8?: boolean
    mult_16?: boolean
    mult_32?: boolean
    mult_64?: boolean
    mult_128?: boolean
    contiguous?: boolean
    tensor_core_candidate?: boolean
    potential_issue?: string | null
  }
}
