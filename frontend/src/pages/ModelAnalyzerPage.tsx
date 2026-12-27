import { useEffect, useState } from 'react'
import { Bar, BarChart, CartesianGrid, ResponsiveContainer, Tooltip, XAxis, YAxis } from 'recharts'
import { LayersMark } from '../components/Icons'
import { Play, Upload } from 'lucide-react'
import { api } from '../services/api'
import type { LayerProfileItem } from '../types'
import { ChartCard } from '../charts/ChartCard'
import { Badge, Button, Card, EmptyState, ErrorBanner, PageHeader, StatCard, formatBytes, formatNum } from '../components/ui'

export function ModelAnalyzerPage() {
  const [builtin, setBuiltin] = useState<Array<Record<string, unknown>>>([])
  const [selectedModel, setSelectedModel] = useState('mlp')
  const [hiddenDim, setHiddenDim] = useState(497)
  const [batchSize, setBatchSize] = useState(16)
  const [device, setDevice] = useState('cpu')
  const [loading, setLoading] = useState(false)
  const [result, setResult] = useState<Record<string, unknown> | null>(null)
  const [error, setError] = useState<string | null>(null)

  useEffect(() => {
    api.getModels().then((r) => setBuiltin(r.builtin)).catch(() => {})
  }, [])

  const runAction = async (mode: 'analyze' | 'profile') => {
    setError(null)
    setLoading(true)
    try {
      const cfg = selectedModel === 'mlp' ? { hidden_dim: hiddenDim } : {}
      const res =
        mode === 'analyze'
          ? await api.analyzeModel({ model_name: selectedModel, batch_size: batchSize, config: cfg })
          : await api.profileModel({ model_name: selectedModel, batch_size: batchSize, config: cfg, device })
      setResult(res)
    } catch (e) {
      setError((e as Error).message)
    } finally {
      setLoading(false)
    }
  }

  const handleOnnxUpload = async (file: File | undefined) => {
    if (!file) return
    setError(null)
    setLoading(true)
    try {
      const res = await api.analyzeOnnx(file)
      setResult(res)
    } catch (e) {
      setError((e as Error).message)
    } finally {
      setLoading(false)
    }
  }

  const layers = (result?.layers as LayerProfileItem[]) || []
  const latencyChart = layers
    .filter((l) => (l.measured_latency_ms ?? 0) > 0)
    .slice(0, 18)
    .map((l) => ({
      name: l.layer_name.split('.').slice(-2).join('.'),
      ms: l.measured_latency_ms,
    }))

  return (
    <div>
      <PageHeader
        title="Model Analyzer & Profiler"
        subtitle="Inspect tensor shapes, strides, alignment candidates, analytical FLOPs, and PyTorch Profiler layer latencies."
      />

      {error && <ErrorBanner message={error} />}

      <Card className="mb-6">
        <div className="flex flex-wrap items-end gap-3">
          <label className="text-xs font-medium">
            <span className="mb-1.5 block text-[var(--text-muted)]">Architecture</span>
            <select className="tf-input min-w-[220px]" value={selectedModel} onChange={(e) => setSelectedModel(e.target.value)}>
              {builtin.map((m) => (
                <option key={String(m.name)} value={String(m.name)}>
                  {String(m.display_name)}
                </option>
              ))}
            </select>
          </label>
          {selectedModel === 'mlp' && (
            <label className="text-xs font-medium">
              <span className="mb-1.5 block text-[var(--text-muted)]">MLP Hidden Dim</span>
              <input type="number" className="tf-input w-28 font-mono" value={hiddenDim} onChange={(e) => setHiddenDim(Number(e.target.value))} />
            </label>
          )}
          <label className="text-xs font-medium">
            <span className="mb-1.5 block text-[var(--text-muted)]">Batch</span>
            <input type="number" min={1} max={128} className="tf-input w-20 font-mono" value={batchSize} onChange={(e) => setBatchSize(Number(e.target.value))} />
          </label>
          <label className="text-xs font-medium">
            <span className="mb-1.5 block text-[var(--text-muted)]">Device</span>
            <select className="tf-input" value={device} onChange={(e) => setDevice(e.target.value)}>
              <option value="cpu">CPU</option>
              <option value="cuda">CUDA</option>
            </select>
          </label>
          <Button variant="secondary" onClick={() => runAction('analyze')} disabled={loading}>
            <LayersMark className="h-4 w-4" /> Analyze
          </Button>
          <Button onClick={() => runAction('profile')} disabled={loading}>
            <Play className="h-4 w-4" /> Profile Layers
          </Button>
          <label className="inline-flex cursor-pointer items-center gap-2 rounded-full border border-[#E4D0D0] bg-[#F5EBEB] dark:bg-[#2D2323] dark:border-[#E4D0D0]/20 px-4 py-2.5 text-xs font-medium text-[var(--heading)] transition hover:border-[#D5B4B4] hover:bg-[#E4D0D0]/70 active:scale-[0.97]">
            <Upload className="h-3.5 w-3.5" /> Safe .onnx Upload
            <input
              type="file"
              accept=".onnx"
              className="hidden"
              onChange={(e) => handleOnnxUpload(e.target.files?.[0])}
            />
          </label>
        </div>
      </Card>

      {!result ? (
        <EmptyState
          title="Select a model to inspect"
          description="Analyze computes exact parameter counts, forward-hook tensor shapes/strides, and analytical FLOPs. Profile adds measured end-to-end and per-layer hook timings plus a Chrome trace."
          icon={<LayersMark className="h-6 w-6" />}
        />
      ) : (
        <div className="space-y-6">
          <div className="grid grid-cols-2 gap-4 lg:grid-cols-4">
            <StatCard label="Parameters (exact)" value={formatNum(Number(result.total_params), 0)} tone="navy" />
            <StatCard label="FLOPs (estimate)" value={formatNum(Number(result.estimated_flops), 0)} tone="purple" />
            <StatCard label="Est. Memory" value={formatBytes(Number(result.estimated_memory_bytes))} tone="plum" />
            <StatCard
              label="E2E Latency"
              value={result.measured_e2e_median_ms != null ? `${Number(result.measured_e2e_median_ms).toFixed(4)} ms` : 'Not profiled'}
              tone="rose"
            />
          </div>

          {typeof result.profiling_caveat === 'string' && (
            <div className="rounded-2xl border border-[#D5B4B4] bg-[#F5EBEB] dark:bg-[#2D2323] dark:border-[#E4D0D0]/20 px-4 py-3 text-xs text-[#5C4949] dark:text-[#F5EBEB] leading-relaxed">
              {result.profiling_caveat}
            </div>
          )}

          {latencyChart.length > 0 && (
            <ChartCard
              title="Layer-Wise Hook Latency Breakdown"
              subtitle="Per-layer forward-hook medians (ms). Hook overhead is non-zero and non-additive with fused kernels."
              filename={`layer_profile_${selectedModel}`}
            >
              <ResponsiveContainer width="100%" height={290}>
                <BarChart data={latencyChart} margin={{ top: 10, right: 20, left: 10, bottom: 45 }}>
                  <defs>
                    <linearGradient id="tfLayerGrad" x1="0" y1="0" x2="0" y2="1">
                      <stop offset="0%" stopColor="#867070" />
                      <stop offset="100%" stopColor="#D5B4B4" />
                    </linearGradient>
                  </defs>
                  <CartesianGrid strokeDasharray="3 3" stroke="var(--border)" />
                  <XAxis dataKey="name" angle={-35} textAnchor="end" interval={0} fontSize={10} stroke="var(--text-muted)" />
                  <YAxis fontSize={11} stroke="var(--text-muted)" />
                  <Tooltip contentStyle={{ backgroundColor: 'var(--surface-solid)', borderColor: 'var(--border-strong)', borderRadius: 14, fontSize: 12 }} />
                  <Bar dataKey="ms" name="Median ms" fill="url(#tfLayerGrad)" radius={[8, 8, 0, 0]} />
                </BarChart>
              </ResponsiveContainer>
            </ChartCard>
          )}

          <Card>
            <h2 className="mb-4 text-base font-semibold text-[var(--heading)]">Layer Table ({layers.length})</h2>
            <div className="max-h-[440px] overflow-auto">
              <table className="w-full text-left text-xs">
                <thead className="sticky top-0 bg-[var(--surface-solid)]">
                  <tr className="border-b border-[var(--border)] text-[11px] uppercase tracking-wider text-[var(--text-muted)]">
                    <th className="py-2.5 pr-3 font-semibold">Layer</th>
                    <th className="py-2.5 pr-3 font-semibold">Type</th>
                    <th className="py-2.5 pr-3 font-semibold">Output</th>
                    <th className="py-2.5 pr-3 font-semibold">Params</th>
                    <th className="py-2.5 pr-3 font-semibold">Est. FLOPs</th>
                    <th className="py-2.5 pr-3 font-semibold">Latency</th>
                    <th className="py-2.5 font-semibold">Alignment / Hint</th>
                  </tr>
                </thead>
                <tbody>
                  {layers.map((l) => (
                    <tr key={l.layer_index} className="border-b border-[var(--border)]/60 last:border-0 hover:bg-[var(--surface-subtle)]">
                      <td className="py-2.5 pr-3 font-mono text-[var(--heading)]">{l.layer_name}</td>
                      <td className="py-2.5 pr-3">{l.layer_type}</td>
                      <td className="py-2.5 pr-3 font-mono">[{l.output_shape.join(', ')}]</td>
                      <td className="py-2.5 pr-3 font-mono">{l.params_count.toLocaleString()}</td>
                      <td className="py-2.5 pr-3 font-mono">{formatNum(l.estimated_flops, 0)}</td>
                      <td className="py-2.5 pr-3 font-mono font-medium">
                        {l.measured_latency_ms != null ? `${l.measured_latency_ms.toFixed(4)} ms` : '—'}
                      </td>
                      <td className="py-2.5">
                        {l.alignment_flags?.potential_issue ? (
                          <Badge tone="rose">{l.alignment_flags.potential_issue}</Badge>
                        ) : l.bottleneck_hint && l.bottleneck_hint !== 'balanced_or_insufficient_evidence' ? (
                          <Badge tone="purple">{l.bottleneck_hint}</Badge>
                        ) : (
                          <Badge tone="navy">aligned</Badge>
                        )}
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </Card>
        </div>
      )}
    </div>
  )
}
