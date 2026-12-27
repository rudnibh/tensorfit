import { useState } from 'react'
import {
  CartesianGrid,
  Legend,
  ResponsiveContainer,
  Scatter,
  ScatterChart,
  Tooltip,
  XAxis,
  YAxis,
} from 'recharts'
import { CaliperMark } from '../components/Icons'
import { Scissors } from 'lucide-react'
import { api } from '../services/api'
import { ChartCard } from '../charts/ChartCard'
import { Badge, Button, Card, EmptyState, ErrorBanner, PageHeader, formatBytes, formatNum } from '../components/ui'

export function OptimizerPage() {
  const [modelName, setModelName] = useState('mlp')
  const [hiddenDim, setHiddenDim] = useState(497)
  const [batchSize, setBatchSize] = useState(16)
  const [device, setDevice] = useState('cpu')
  const [objective, setObjective] = useState('latency')
  const [algorithm, setAlgorithm] = useState('local_search')
  const [maxParamInc, setMaxParamInc] = useState(25)
  const [validate, setValidate] = useState(true)
  const [loading, setLoading] = useState(false)
  const [result, setResult] = useState<Record<string, unknown> | null>(null)
  const [pruningRes, setPruningRes] = useState<Record<string, unknown> | null>(null)
  const [pruningLoading, setPruningLoading] = useState(false)
  const [error, setError] = useState<string | null>(null)

  const handleSearch = async () => {
    setError(null)
    setLoading(true)
    try {
      const base_config = modelName === 'mlp' ? { hidden_dim: hiddenDim } : {}
      const res = await api.searchOptimizer({
        model_name: modelName,
        base_config,
        batch_size: batchSize,
        device,
        objective,
        search_algorithm: algorithm,
        max_param_increase_pct: maxParamInc,
        validate_empirically: validate,
        budget: 10,
      })
      setResult(res)
    } catch (e) {
      setError((e as Error).message)
    } finally {
      setLoading(false)
    }
  }

  const handlePruning = async () => {
    setError(null)
    setPruningLoading(true)
    try {
      const res = await api.runPruning({ dataset: 'fashion_mnist', device, epochs: 3 })
      setPruningRes(res)
    } catch (e) {
      setError((e as Error).message)
    } finally {
      setPruningLoading(false)
    }
  }

  const candidates = (result?.candidates as Array<Record<string, unknown>>) || []
  const baseline = result?.baseline as Record<string, unknown> | undefined
  const best = result?.best_candidate as Record<string, unknown> | undefined
  const paretoPts = candidates
    .filter((c) => c.effective_latency_ms != null && c.params_proposed != null)
    .map((c) => ({
      params: Number(c.params_proposed),
      latency: Number(c.effective_latency_ms),
      name: String(c.architecture_name),
      isPareto: Boolean(c.is_pareto),
    }))

  return (
    <div>
      <PageHeader
        title="Architecture Optimizer"
        subtitle="Generate dependency-preserving candidates, inspect Pareto frontiers, and compare predicted vs. empirically validated speedups."
      />

      {error && <ErrorBanner message={error} />}

      <Card className="mb-6">
        <div className="flex flex-wrap items-end gap-3">
          <label className="text-xs font-medium">
            <span className="mb-1.5 block text-[var(--text-muted)]">Model</span>
            <select className="tf-input" value={modelName} onChange={(e) => setModelName(e.target.value)}>
              <option value="mlp">MLP</option>
              <option value="cnn">CNN</option>
              <option value="transformer_encoder">Transformer Encoder</option>
              <option value="attention_net">Attention Net</option>
            </select>
          </label>
          {modelName === 'mlp' && (
            <label className="text-xs font-medium">
              <span className="mb-1.5 block text-[var(--text-muted)]">Base Hidden Dim</span>
              <input type="number" className="tf-input w-24 font-mono" value={hiddenDim} onChange={(e) => setHiddenDim(Number(e.target.value))} />
            </label>
          )}
          <label className="text-xs font-medium">
            <span className="mb-1.5 block text-[var(--text-muted)]">Batch</span>
            <input type="number" className="tf-input w-20 font-mono" value={batchSize} onChange={(e) => setBatchSize(Number(e.target.value))} />
          </label>
          <label className="text-xs font-medium">
            <span className="mb-1.5 block text-[var(--text-muted)]">Objective</span>
            <select className="tf-input" value={objective} onChange={(e) => setObjective(e.target.value)}>
              <option value="latency">Minimize latency</option>
              <option value="size">Minimize size</option>
              <option value="throughput">Maximize throughput</option>
              <option value="memory">Minimize memory</option>
              <option value="balanced">Balanced</option>
            </select>
          </label>
          <label className="text-xs font-medium">
            <span className="mb-1.5 block text-[var(--text-muted)]">Search</span>
            <select className="tf-input" value={algorithm} onChange={(e) => setAlgorithm(e.target.value)}>
              <option value="local_search">Local search</option>
              <option value="grid_search">Grid search</option>
              <option value="random_search">Random search</option>
            </select>
          </label>
          <label className="text-xs font-medium">
            <span className="mb-1.5 block text-[var(--text-muted)]">Max Params +%</span>
            <input type="number" className="tf-input w-20 font-mono" value={maxParamInc} onChange={(e) => setMaxParamInc(Number(e.target.value))} />
          </label>
          <label className="text-xs font-medium">
            <span className="mb-1.5 block text-[var(--text-muted)]">Device</span>
            <select className="tf-input" value={device} onChange={(e) => setDevice(e.target.value)}>
              <option value="cpu">CPU</option>
              <option value="cuda">CUDA</option>
            </select>
          </label>
          <label className="flex items-center gap-2 pb-2 text-xs font-medium">
            <input type="checkbox" className="accent-[#867070]" checked={validate} onChange={(e) => setValidate(e.target.checked)} />
            Validate on hardware
          </label>
          <Button onClick={handleSearch} disabled={loading}>
            <CaliperMark className="h-4 w-4" /> {loading ? 'Searching...' : 'Find candidates'}
          </Button>
          <Button variant="secondary" onClick={handlePruning} disabled={pruningLoading}>
            <Scissors className="h-4 w-4" /> {pruningLoading ? 'Running Exp G...' : 'Run Pruning Exp G'}
          </Button>
        </div>
      </Card>

      {result && baseline && (
        <div className="mb-6 space-y-6">
          {best && (
            <div className="grid grid-cols-1 gap-5 md:grid-cols-2">
              <Card>
                <div className="mb-3 flex items-center justify-between">
                  <span className="text-[11px] font-semibold uppercase tracking-wider text-[var(--text-muted)]">Original Architecture</span>
                  <Badge tone="neutral">baseline</Badge>
                </div>
                <div className="font-mono text-2xl font-semibold text-[var(--heading)]">
                  {Number(baseline.median_ms).toFixed(4)} ms
                </div>
                <div className="mt-3 space-y-1 font-mono text-xs text-[var(--text-muted)]">
                  <div>Params: {Number(baseline.params).toLocaleString()}</div>
                  <div>Est. FLOPs: {formatNum(Number(baseline.flops), 0)}</div>
                  <div>Est. Memory: {formatBytes(Number(baseline.memory_bytes))}</div>
                </div>
              </Card>
              <Card className="relative overflow-hidden">
                <div className="absolute inset-x-0 top-0 h-[3px] bg-gradient-to-r from-[#867070] to-[#D5B4B4]" />
                <div className="mb-3 flex items-center justify-between">
                  <span className="text-[11px] font-semibold uppercase tracking-wider text-[#867070] dark:text-[#D5B4B4]">Top Candidate</span>
                  <Badge tone={best.validation_status === 'validated' ? 'navy' : 'plum'}>
                    {String(best.validation_status)}
                  </Badge>
                </div>
                <div className="flex flex-wrap items-baseline gap-2.5">
                  <span className="font-mono text-2xl font-semibold text-[var(--heading)]">
                    {best.effective_latency_ms != null ? `${Number(best.effective_latency_ms).toFixed(4)} ms` : '—'}
                  </span>
                  {best.speedup_vs_original != null && (
                    <Badge tone="rose">{Number(best.speedup_vs_original).toFixed(2)}× speedup</Badge>
                  )}
                </div>
                <div className="mt-3 space-y-1 font-mono text-xs text-[var(--text-muted)]">
                  <div>{String(best.architecture_name)} · {String(best.modification_type)}</div>
                  <div>Params: {Number(best.params_proposed).toLocaleString()} ({Number(best.params_delta_pct) > 0 ? '+' : ''}{Number(best.params_delta_pct).toFixed(1)}%)</div>
                  <div>Est. Memory: {formatBytes(Number(best.memory_proposed_bytes))}</div>
                </div>
                <p className="mt-3 text-[11px] text-[#766363] dark:text-[#E4D0D0] leading-relaxed">
                  {String(result.pretrained_weights_notice)}
                </p>
              </Card>
            </div>
          )}

          {paretoPts.length > 0 && (
            <ChartCard
              title="Architecture Pareto Frontier (Params vs. Latency)"
              subtitle="Deep Navy points are non-dominated Pareto-optimal architectures."
              filename={`pareto_${modelName}`}
            >
              <ResponsiveContainer width="100%" height={290}>
                <ScatterChart margin={{ top: 10, right: 20, left: 10, bottom: 10 }}>
                  <CartesianGrid strokeDasharray="3 3" stroke="var(--border)" />
                  <XAxis type="number" dataKey="params" name="Parameters" fontSize={11} stroke="var(--text-muted)" />
                  <YAxis type="number" dataKey="latency" name="Latency (ms)" fontSize={11} stroke="var(--text-muted)" />
                  <Tooltip contentStyle={{ backgroundColor: 'var(--surface-solid)', borderColor: 'var(--border-strong)', borderRadius: 14, fontSize: 12 }} />
                  <Legend wrapperStyle={{ fontSize: 11 }} />
                  <Scatter name="Pareto optimal" data={paretoPts.filter((p) => p.isPareto)} fill="#867070" />
                  <Scatter name="Dominated" data={paretoPts.filter((p) => !p.isPareto)} fill="#D5B4B4" />
                </ScatterChart>
              </ResponsiveContainer>
            </ChartCard>
          )}

          <Card>
            <h2 className="mb-4 text-base font-semibold text-[var(--heading)]">Candidate Table ({candidates.length})</h2>
            <div className="overflow-x-auto">
              <table className="w-full text-left text-xs">
                <thead>
                  <tr className="border-b border-[var(--border)] text-[11px] uppercase tracking-wider text-[var(--text-muted)]">
                    <th className="py-2.5 pr-3 font-semibold">Candidate</th>
                    <th className="py-2.5 pr-3 font-semibold">Modification</th>
                    <th className="py-2.5 pr-3 font-semibold">Latency (ms)</th>
                    <th className="py-2.5 pr-3 font-semibold">Speedup</th>
                    <th className="py-2.5 pr-3 font-semibold">Params Δ</th>
                    <th className="py-2.5 pr-3 font-semibold">Pareto</th>
                    <th className="py-2.5 font-semibold">Status</th>
                  </tr>
                </thead>
                <tbody>
                  {candidates.map((c) => (
                    <tr key={String(c.architecture_name)} className="border-b border-[var(--border)]/60 last:border-0 hover:bg-[var(--surface-subtle)]">
                      <td className="py-2.5 pr-3 font-mono text-[var(--heading)]">{String(c.architecture_name)}</td>
                      <td className="py-2.5 pr-3">{String(c.modification_type)}</td>
                      <td className="py-2.5 pr-3 font-mono">
                        {c.effective_latency_ms != null ? Number(c.effective_latency_ms).toFixed(4) : '—'}
                      </td>
                      <td className="py-2.5 pr-3 font-mono font-semibold text-[#867070] dark:text-[#D5B4B4]">
                        {c.speedup_vs_original != null ? `${Number(c.speedup_vs_original).toFixed(3)}×` : '—'}
                      </td>
                      <td className="py-2.5 pr-3 font-mono">
                        {Number(c.params_delta_pct) > 0 ? '+' : ''}{Number(c.params_delta_pct).toFixed(1)}%
                      </td>
                      <td className="py-2.5 pr-3">{c.is_pareto ? <Badge tone="navy">Pareto</Badge> : '—'}</td>
                      <td className="py-2.5">
                        <Badge tone={c.validation_status === 'validated' ? 'purple' : 'plum'}>
                          {String(c.validation_status)}
                        </Badge>
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </Card>
        </div>
      )}

      {pruningRes && (
        <Card className="mb-6">
          <h2 className="mb-1 text-base font-semibold text-[var(--heading)]">Experiment G — Conventional vs. Hardware-Aware Pruning</h2>
          <p className="mb-4 text-xs text-[var(--text-muted)]">
            Dataset used: <span className="font-mono">{String(pruningRes.dataset_used)}</span>
          </p>
          <div className="overflow-x-auto">
            <table className="w-full text-left text-xs">
              <thead>
                <tr className="border-b border-[var(--border)] text-[11px] uppercase tracking-wider text-[var(--text-muted)]">
                  <th className="py-2.5 pr-3 font-semibold">Variant</th>
                  <th className="py-2.5 pr-3 font-semibold">Width</th>
                  <th className="py-2.5 pr-3 font-semibold">Params</th>
                  <th className="py-2.5 pr-3 font-semibold">Accuracy</th>
                  <th className="py-2.5 pr-3 font-semibold">Latency (ms)</th>
                  <th className="py-2.5 font-semibold">Speedup</th>
                </tr>
              </thead>
              <tbody>
                {((pruningRes.variants as Array<Record<string, unknown>>) || []).map((v) => (
                  <tr key={String(v.variant)} className="border-b border-[var(--border)]/60 last:border-0 hover:bg-[var(--surface-subtle)]">
                    <td className="py-2.5 pr-3 font-mono text-[var(--heading)]">{String(v.variant)}</td>
                    <td className="py-2.5 pr-3 font-mono">{String(v.hidden_dim)}</td>
                    <td className="py-2.5 pr-3 font-mono">{Number(v.params).toLocaleString()}</td>
                    <td className="py-2.5 pr-3 font-mono">{(Number(v.accuracy) * 100).toFixed(2)}%</td>
                    <td className="py-2.5 pr-3 font-mono">{Number(v.median_ms).toFixed(4)}</td>
                    <td className="py-2.5 font-mono font-semibold text-[#867070] dark:text-[#D5B4B4]">{Number(v.speedup_vs_original).toFixed(3)}×</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </Card>
      )}

      {!result && !pruningRes && (
        <EmptyState
          title="Run an architecture search or pruning experiment"
          description="TensorFit searches valid hardware-friendly architectures preserving residual and attention-head constraints, then validates candidates on actual hardware."
          icon={<CaliperMark className="h-6 w-6" />}
        />
      )}
    </div>
  )
}
