const API_BASE = (import.meta as unknown as { env?: Record<string, string> }).env?.VITE_API_BASE_URL || ''

async function request<T>(path: string, init?: RequestInit): Promise<T> {
  const res = await fetch(`${API_BASE}${path}`, {
    headers: {
      ...(init?.body instanceof FormData ? {} : { 'Content-Type': 'application/json' }),
      ...(init?.headers || {}),
    },
    ...init,
  })
  if (!res.ok) {
    let detail = `${res.status} ${res.statusText}`
    try {
      const json = await res.json()
      if (json?.detail) detail = typeof json.detail === 'string' ? json.detail : JSON.stringify(json.detail)
    } catch {
      // ignore non-JSON error
    }
    throw new Error(detail)
  }
  return res.json() as Promise<T>
}

export const api = {
  getSystem: () => request<import('../types').SystemOverview>('/api/system'),
  getHardware: () => request<import('../types').EnvironmentSnapshot>('/api/hardware'),
  getPresets: () => request<{ presets: Record<string, Record<string, unknown>> }>('/api/presets'),
  getModels: () =>
    request<{ builtin: Array<Record<string, unknown>>; analyzed: Array<Record<string, unknown>> }>('/api/models'),
  analyzeModel: (payload: { model_name: string; batch_size?: number; config?: Record<string, unknown>; dtype?: string }) =>
    request<Record<string, unknown>>('/api/models/analyze', { method: 'POST', body: JSON.stringify(payload) }),
  analyzeOnnx: (file: File) => {
    const fd = new FormData()
    fd.append('file', file)
    return request<Record<string, unknown>>('/api/models/analyze-onnx', { method: 'POST', body: fd })
  },
  profileModel: (payload: { model_name: string; batch_size?: number; config?: Record<string, unknown>; device: string; warmup_iters?: number; measure_iters?: number }) =>
    request<Record<string, unknown>>('/api/models/profile', { method: 'POST', body: JSON.stringify(payload) }),
  analyzeAlignment: (payload: Record<string, unknown>) =>
    request<Record<string, unknown>>('/api/alignment/analyze', { method: 'POST', body: JSON.stringify(payload) }),
  createBenchmark: (payload: Record<string, unknown>) =>
    request<{ experiment_id: number; status: string; total_configs: number; queue_position: number; websocket_url: string }>(
      '/api/benchmarks',
      { method: 'POST', body: JSON.stringify(payload) },
    ),
  listBenchmarks: () => request<{ benchmarks: Array<import('../types').ExperimentSummary> }>('/api/benchmarks'),
  getBenchmark: (id: number) => request<Record<string, unknown>>(`/api/benchmarks/${id}`),
  getBenchmarkResults: (id: number) => request<Record<string, unknown>>(`/api/benchmarks/${id}/results`),
  cancelBenchmark: (id: number) => request<Record<string, unknown>>(`/api/benchmarks/${id}/cancel`, { method: 'POST' }),
  trainPredictor: (payload: Record<string, unknown>) =>
    request<Record<string, unknown>>('/api/predictor/train', { method: 'POST', body: JSON.stringify(payload) }),
  predictLatency: (payload: Record<string, unknown>) =>
    request<Record<string, unknown>>('/api/predictor/predict', { method: 'POST', body: JSON.stringify(payload) }),
  getPredictorEval: (modelId?: number) =>
    request<Record<string, unknown>>(`/api/predictor/evaluation${modelId ? `?model_id=${modelId}` : ''}`),
  searchOptimizer: (payload: Record<string, unknown>) =>
    request<Record<string, unknown>>('/api/optimizer/search', { method: 'POST', body: JSON.stringify(payload) }),
  validateCandidate: (payload: Record<string, unknown>) =>
    request<Record<string, unknown>>('/api/optimizer/validate', { method: 'POST', body: JSON.stringify(payload) }),
  compareRuntimes: (payload: Record<string, unknown>) =>
    request<Record<string, unknown>>('/api/runtime/compare', { method: 'POST', body: JSON.stringify(payload) }),
  runPruning: (payload: Record<string, unknown>) =>
    request<Record<string, unknown>>('/api/experiments/pruning', { method: 'POST', body: JSON.stringify(payload) }),
  runNativeBench: (payload: Record<string, unknown>) =>
    request<Record<string, unknown>>('/api/native/benchmark', { method: 'POST', body: JSON.stringify(payload) }),
  listExperiments: () =>
    request<{ experiments: Array<import('../types').ExperimentSummary>; notes: Array<Record<string, unknown>> }>('/api/experiments'),
  getExperiment: (id: number) => request<Record<string, unknown>>(`/api/experiments/${id}`),
  createNote: (payload: Record<string, unknown>) =>
    request<Record<string, unknown>>('/api/research/notes', { method: 'POST', body: JSON.stringify(payload) }),
  exportUrl: (id: number, fmt: string) => `${API_BASE}/api/experiments/${id}/export?format=${fmt}`,
  wsUrl: (id: number) => {
    const proto = window.location.protocol === 'https:' ? 'wss:' : 'ws:'
    const host = API_BASE ? API_BASE.replace(/^https?:\/\//, '') : window.location.host
    return `${proto}//${host}/ws/experiments/${id}`
  },
}
