import { useEffect, useMemo, useState } from 'react'
import { useSearchParams } from 'react-router-dom'
import {
  CartesianGrid,
  Legend,
  Line,
  LineChart,
  ResponsiveContainer,
  Scatter,
  ScatterChart,
  Tooltip,
  XAxis,
  YAxis,
  ZAxis,
} from 'recharts'
import { AlignMark } from '../components/Icons'
import { Search } from 'lucide-react'
import { api } from '../services/api'
import type { BenchmarkRow, ExperimentSummary } from '../types'
import { ChartCard } from '../charts/ChartCard'
import { BatchDimHeatmap } from '../charts/Heatmap'
import { Badge, Button, Card, EmptyState, ErrorBanner, PageHeader, SegmentedControl } from '../components/ui'

const SERIES_COLORS = ['#867070', '#B68C8C', '#D5B4B4', '#6E5555', '#9E7B7B', '#C9A9A9']

export function AlignmentExplorerPage() {
  const [params] = useSearchParams()
  const [experiments, setExperiments] = useState<ExperimentSummary[]>([])
  const [expId, setExpId] = useState<number | null>(params.get('exp') ? Number(params.get('exp')) : null)
  const [rows, setRows] = useState<BenchmarkRow[]>([])
  const [summary, setSummary] = useState<Record<string, unknown>>({})
  const [opFilter, setOpFilter] = useState('linear')
  const [devFilter, setDevFilter] = useState('all')
  const [precFilter, setPrecFilter] = useState('all')
  const [scaleMode, setScaleMode] = useState<'linear' | 'log'>('linear')

  // Live alignment neighbor probe
  const [probeDim, setProbeDim] = useState(497)
  const [probeBatch, setProbeBatch] = useState(16)
  const [probeDevice, setProbeDevice] = useState('cpu')
  const [probeLoading, setProbeLoading] = useState(false)
  const [probeResult, setProbeResult] = useState<Record<string, unknown> | null>(null)
  const [error, setError] = useState<string | null>(null)

  useEffect(() => {
    api.listBenchmarks().then((res) => {
      const done = res.benchmarks.filter((b) => b.status === 'completed')
      setExperiments(done)
      if (!expId && done.length > 0) setExpId(done[0].id)
    }).catch((e) => setError(e.message))
  }, [])

  useEffect(() => {
    if (!expId) return
    api.getBenchmarkResults(expId).then((res) => {
      setRows((res.results as BenchmarkRow[]) || [])
      const m = res.manifest as Record<string, unknown>
      setSummary((m?.summary as Record<string, unknown>) || {})
    }).catch((e) => setError(e.message))
  }, [expId])

  const filtered = useMemo(
    () =>
      rows.filter(
        (r) =>
          r.status === 'completed' &&
          r.median_ms != null &&
          (opFilter === 'all' || r.operation === opFilter) &&
          (devFilter === 'all' || r.device === devFilter) &&
          (precFilter === 'all' || r.precision === precFilter),
      ),
    [rows, opFilter, devFilter, precFilter],
  )

  const ops = useMemo(() => Array.from(new Set(rows.map((r) => r.operation))), [rows])
  const devs = useMemo(() => Array.from(new Set(rows.map((r) => r.device))), [rows])
  const precs = useMemo(() => Array.from(new Set(rows.map((r) => r.precision))), [rows])
  const batches = useMemo(() => Array.from(new Set(filtered.map((r) => r.batch_size))).sort((a, b) => a - b), [filtered])

  const lineData = useMemo(() => {
    const byDim = new Map<number, Record<string, number>>()
    for (const r of filtered) {
      const entry = byDim.get(r.n) || { dim: r.n }
      entry[`B${r.batch_size}`] = r.median_ms as number
      byDim.set(r.n, entry)
    }
    return Array.from(byDim.values()).sort((a, b) => a.dim - b.dim)
  }, [filtered])

  const heatmapData = useMemo(
    () => filtered.map((r) => ({ row: r.batch_size, col: r.n, value: r.median_ms as number })),
    [filtered],
  )

  const flopsScatter = useMemo(
    () =>
      filtered
        .filter((r) => r.flops_estimate && r.median_ms)
        .map((r) => ({
          flops: r.flops_estimate as number,
          latency: r.median_ms as number,
          dim: r.n,
          batch: r.batch_size,
          aligned: r.n % 64 === 0,
        })),
    [filtered],
  )

  const handleProbe = async () => {
    setError(null)
    setProbeLoading(true)
    try {
      const res = await api.analyzeAlignment({
        dimension: probeDim,
        batch_size: probeBatch,
        device: probeDevice,
        operation: 'linear',
        precision: 'fp32',
      })
      setProbeResult(res)
    } catch (e) {
      setError((e as Error).message)
    } finally {
      setProbeLoading(false)
    }
  }

  const inversions = (summary.top_inversions as Array<Record<string, unknown>>) || []

  return (
    <div>
      <PageHeader
        title="Alignment Explorer"
        subtitle="Inspect dimension-vs-latency cliffs, batch sensitivity heatmaps, and empirically observed performance inversions."
        actions={
          <div className="flex flex-wrap items-center gap-2">
            <select className="tf-input text-xs" value={expId ?? ''} onChange={(e) => setExpId(Number(e.target.value))}>
              {experiments.length === 0 && <option value="">No completed sweeps</option>}
              {experiments.map((e) => (
                <option key={e.id} value={e.id}>
                  #{e.id} {e.name}
                </option>
              ))}
            </select>
            <select className="tf-input text-xs" value={opFilter} onChange={(e) => setOpFilter(e.target.value)}>
              <option value="all">All ops</option>
              {ops.map((o) => <option key={o} value={o}>{o}</option>)}
            </select>
            <select className="tf-input text-xs" value={devFilter} onChange={(e) => setDevFilter(e.target.value)}>
              <option value="all">All devices</option>
              {devs.map((d) => <option key={d} value={d}>{d}</option>)}
            </select>
            <select className="tf-input text-xs" value={precFilter} onChange={(e) => setPrecFilter(e.target.value)}>
              <option value="all">All precisions</option>
              {precs.map((p) => <option key={p} value={p}>{p}</option>)}
            </select>
          </div>
        }
      />

      {error && <ErrorBanner message={error} />}

      {/* Live Neighbor Comparison Tool */}
      <Card className="mb-6">
        <div className="mb-4 flex flex-wrap items-end justify-between gap-4">
          <div>
            <h2 className="text-base font-semibold text-[var(--heading)]">Live Alignment Neighbor Probe</h2>
            <p className="text-xs text-[var(--text-muted)]">
              Benchmark any hidden dimension (e.g., 497) against nearby aligned candidates directly on your hardware.
            </p>
          </div>
          <div className="flex flex-wrap items-center gap-2">
            <input type="number" className="tf-input w-24 font-mono text-xs" value={probeDim} onChange={(e) => setProbeDim(Number(e.target.value))} />
            <input type="number" className="tf-input w-20 font-mono text-xs" value={probeBatch} onChange={(e) => setProbeBatch(Number(e.target.value))} title="Batch size" />
            <select className="tf-input text-xs" value={probeDevice} onChange={(e) => setProbeDevice(e.target.value)}>
              <option value="cpu">CPU</option>
              <option value="cuda">CUDA</option>
            </select>
            <Button onClick={handleProbe} disabled={probeLoading}>
              <Search className="h-3.5 w-3.5" /> {probeLoading ? 'Benchmarking...' : 'Compare Neighbors'}
            </Button>
          </div>
        </div>
        {probeResult && (
          <div className="grid grid-cols-2 gap-3 sm:grid-cols-4 lg:grid-cols-7">
            {((probeResult.candidates as Array<Record<string, unknown>>) || []).map((c) => {
              const isBest = (probeResult.best_candidate as Record<string, unknown>)?.dim === c.dim
              const isOrig = Boolean(c.is_original)
              const delta = c.latency_delta_pct as number | undefined
              return (
                <div
                  key={String(c.dim)}
                  className={`rounded-2xl border p-3.5 transition-all ${
                    isBest
                      ? 'border-[#867070] bg-[#867070] text-white shadow-md'
                      : isOrig
                      ? 'border-[#D5B4B4] bg-[#E4D0D0]/65 dark:bg-[#3A2E2E]'
                      : 'border-[var(--border)] bg-[var(--surface-subtle)]'
                  }`}
                >
                  <div className="flex items-center justify-between gap-1">
                    <span className="font-mono text-sm font-semibold">{String(c.dim)}</span>
                    {isBest ? <Badge tone="rose">best</Badge> : isOrig ? <Badge tone="purple">orig</Badge> : null}
                  </div>
                  <div className="mt-2 font-mono text-xs">
                    {c.median_ms != null ? `${Number(c.median_ms).toFixed(4)} ms` : String(c.skip_reason || 'skipped')}
                  </div>
                  {delta != null && !isOrig && (
                    <div className={`mt-1 font-mono text-[11px] font-medium ${isBest ? 'text-white/90' : delta < 0 ? 'text-[#5C4949] dark:text-[#F5EBEB]' : 'text-[#867070] dark:text-[#D5B4B4]'}`}>
                      {delta > 0 ? '+' : ''}{delta.toFixed(1)}% vs {probeDim}
                    </div>
                  )}
                </div>
              )
            })}
          </div>
        )}
      </Card>

      {filtered.length === 0 ? (
        <EmptyState
          title="No alignment dataset loaded"
          description="Select a completed benchmark experiment or run Experiment A (alignment) in the Benchmark Lab."
          icon={<AlignMark className="h-6 w-6" />}
        />
      ) : (
        <div className="space-y-6">
          <ChartCard
            title="Median Latency vs. Tensor Dimension"
            subtitle="One series per batch size. Non-monotonic drops reveal alignment cliffs."
            filename={`alignment_curve_exp${expId}`}
            controls={
              <SegmentedControl
                value={scaleMode}
                onChange={setScaleMode}
                options={[
                  { value: 'linear', label: 'Linear Y' },
                  { value: 'log', label: 'Log Y' },
                ]}
              />
            }
          >
            <ResponsiveContainer width="100%" height={360}>
              <LineChart data={lineData} margin={{ top: 14, right: 20, left: 10, bottom: 26 }}>
                <CartesianGrid strokeDasharray="3 3" stroke="var(--border)" />
                <XAxis
                  dataKey="dim"
                  stroke="var(--text-muted)"
                  fontSize={11}
                  label={{ value: 'Dimension N', position: 'insideBottom', offset: -14, fontSize: 11, fill: 'var(--text-muted)' }}
                />
                <YAxis
                  scale={scaleMode === 'log' ? 'log' : 'auto'}
                  domain={scaleMode === 'log' ? ['auto', 'auto'] : [0, 'auto']}
                  stroke="var(--text-muted)"
                  fontSize={11}
                  label={{ value: 'Median Latency (ms)', angle: -90, position: 'insideLeft', fontSize: 11, fill: 'var(--text-muted)' }}
                />
                <Tooltip contentStyle={{ backgroundColor: 'var(--surface)', borderColor: 'var(--border-strong)', borderRadius: 10, fontSize: 12 }} />
                <Legend verticalAlign="top" align="right" height={30} wrapperStyle={{ fontSize: 11 }} />
                {batches.map((b, i) => (
                  <Line
                    key={b}
                    type="linear"
                    dataKey={`B${b}`}
                    name={`Batch ${b}`}
                    stroke={SERIES_COLORS[i % SERIES_COLORS.length]}
                    strokeWidth={1.9}
                    dot={{ r: 3 }}
                  />
                ))}
              </LineChart>
            </ResponsiveContainer>
          </ChartCard>

          <ChartCard
            title="Batch Size × Dimension Heatmap"
            subtitle="Log-scaled median latency across tested widths and batch sizes."
            filename={`heatmap_exp${expId}`}
          >
            <BatchDimHeatmap data={heatmapData} />
          </ChartCard>

          <ChartCard
            title="FLOPs vs. Measured Latency"
            subtitle="Log-log scatter contrasting analytical FLOP count against empirical runtime."
            filename={`flops_vs_latency_exp${expId}`}
          >
            <ResponsiveContainer width="100%" height={300}>
              <ScatterChart margin={{ top: 10, right: 20, left: 10, bottom: 10 }}>
                <CartesianGrid strokeDasharray="3 3" stroke="var(--border)" />
                <XAxis type="number" dataKey="flops" scale="log" domain={['auto', 'auto']} name="FLOPs" stroke="var(--text-muted)" fontSize={11} />
                <YAxis type="number" dataKey="latency" scale="log" domain={['auto', 'auto']} name="Latency (ms)" stroke="var(--text-muted)" fontSize={11} />
                <ZAxis range={[48, 48]} />
                <Tooltip cursor={{ strokeDasharray: '3 3' }} contentStyle={{ backgroundColor: 'var(--surface)', borderColor: 'var(--border-strong)', borderRadius: 10, fontSize: 12 }} />
                <Legend verticalAlign="top" align="right" height={28} wrapperStyle={{ fontSize: 11 }} />
                <Scatter name="Multiple of 64" data={flopsScatter.filter((d) => d.aligned)} fill="#867070" />
                <Scatter name="Other dimensions" data={flopsScatter.filter((d) => !d.aligned)} fill="#D5B4B4" />
              </ScatterChart>
            </ResponsiveContainer>
          </ChartCard>

          <Card>
            <h2 className="mb-4 text-base font-semibold text-[var(--heading)]">
              Observed Performance Inversions ({inversions.length})
            </h2>
            {inversions.length === 0 ? (
              <p className="text-xs text-[var(--text-muted)]">No performance inversions detected in this sweep.</p>
            ) : (
              <div className="overflow-x-auto">
                <table className="w-full text-left text-xs">
                  <thead>
                    <tr className="border-b border-[var(--border)] text-[11px] uppercase tracking-wider text-[var(--text-muted)]">
                      <th className="py-2.5 pr-3 font-semibold">Op / Batch</th>
                      <th className="py-2.5 pr-3 font-semibold">Smaller → Larger</th>
                      <th className="py-2.5 pr-3 font-semibold">Params Δ</th>
                      <th className="py-2.5 pr-3 font-semibold">FLOPs Δ</th>
                      <th className="py-2.5 pr-3 font-semibold">Speedup</th>
                      <th className="py-2.5 font-semibold">95% CI</th>
                    </tr>
                  </thead>
                  <tbody>
                    {inversions.slice(0, 15).map((inv, idx) => {
                      const gk = inv.group_key as Record<string, unknown>
                      return (
                        <tr key={idx} className="border-b border-[var(--border)]/60 last:border-0 hover:bg-[var(--surface-subtle)]">
                          <td className="py-3 pr-3 font-mono">{String(gk?.operation)} B={String(gk?.batch_size)}</td>
                          <td className="py-3 pr-3 font-mono">
                            {String(inv.smaller_dim)} ({Number(inv.smaller_median_ms).toFixed(4)}ms) → {String(inv.larger_dim)} ({Number(inv.larger_median_ms).toFixed(4)}ms)
                          </td>
                          <td className="py-3 pr-3 font-mono text-[#766363] dark:text-[#E4D0D0]">+{Number(inv.params_increase_pct).toFixed(1)}%</td>
                          <td className="py-3 pr-3 font-mono text-[#766363] dark:text-[#E4D0D0]">+{Number(inv.flops_increase_pct).toFixed(1)}%</td>
                          <td className="py-3 pr-3 font-mono font-semibold text-[#867070] dark:text-[#D5B4B4]">{Number(inv.latency_speedup).toFixed(3)}×</td>
                          <td className="py-3">
                            <Badge tone={inv.ci_separated ? 'navy' : 'neutral'}>
                              {inv.ci_separated ? 'Separated' : 'Overlapping'}
                            </Badge>
                          </td>
                        </tr>
                      )
                    })}
                  </tbody>
                </table>
              </div>
            )}
          </Card>
        </div>
      )}
    </div>
  )
}
