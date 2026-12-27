import { describe, it, expect, vi, beforeEach } from 'vitest'
import { render, screen } from '@testing-library/react'
import App from './App'

describe('TensorFit Frontend', () => {
  beforeEach(() => {
    vi.stubGlobal(
      'fetch',
      vi.fn().mockResolvedValue({
        ok: true,
        json: async () => ({
          environment: {
            cpu: {
              model_name: 'Test CPU',
              architecture: 'x86_64',
              physical_cores: 4,
              logical_cores: 8,
              instruction_sets: ['avx2'],
              total_ram_bytes: 16e9,
              available_ram_bytes: 8e9,
              cache_sizes: { L1_Data: '32K' },
              pytorch_num_threads: 4,
              pytorch_interop_threads: 4,
              blas_backend: 'OpenBLAS',
            },
            gpus: [],
            software: {
              os_name: 'Linux',
              os_release: '6.x',
              python_version: '3.12',
              numpy_version: '2.0',
              pytorch_version: '2.5',
              execution_backends: ['cpu'],
              onnxruntime_providers: ['CPUExecutionProvider'],
              quantized_engines: [],
            },
            fingerprint: 'abc123',
          },
          stats: {
            total_experiments: 0,
            completed_experiments: 0,
            benchmark_configs_tested: 0,
            observed_inversions: 0,
            ci_separated_inversions: 0,
            best_validated_speedup: null,
            latest_predictor_r2: null,
            latest_predictor_mdape_pct: null,
          },
          recent_experiments: [],
          presets: ['alignment'],
        }),
      }),
    )
  })

  it('renders navigation and honest empty state on Overview', async () => {
    render(<App />)
    expect(screen.getAllByText('TensorFit').length).toBeGreaterThanOrEqual(1)
    expect(await screen.findByText('No experiments recorded yet')).toBeInTheDocument()
    expect(screen.getByText('Benchmark Lab')).toBeInTheDocument()
    expect(screen.getAllByText('Alignment Explorer').length).toBeGreaterThanOrEqual(1)
  })
})
