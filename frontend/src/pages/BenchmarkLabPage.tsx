import { useEffect, useRef, useState } from 'react'
import { useSearchParams, Link } from 'react-router-dom'
import { Play, Square, Terminal, ExternalLink } from 'lucide-react'
import { api } from '../services/api'
import type { BenchmarkRow, ExperimentSummary } from '../types'
import { Badge, Button, Card, EmptyState, ErrorBanner, PageHeader } from '../components/ui'

const DEFAULT_DIM_STR = '63,64,65,127,128,129,255,256,257,497,511,512,513'

export function BenchmarkLabPage() {
  const [params] = useSearchParams()
  const [presets, setPresets] = useState<Record<string, Record<string, unknown>>>({})
  const [selectedPreset, setSelectedPreset] = useState(params.get('preset') || 'quick')
  const [operation, setOperation] = useState('linear')
  const [device, setDevice] = useState('cpu')
  const [precision, setPrecision] = useState('fp32')
  const [dimensions, setDimensions] = useState(DEFAULT_DIM_STR)
  const [batchSizes, setBatchSizes] = useState('1,16,32')
  const [warmup, setWarmup] = useState(8)
  const [iters, setIters] = useState(25)
  const [threads, setThreads] = useState(4)
  const [contiguous, setContiguous] = useState<'true' | 'false' | 'both'>('true')
  const [cudaAvailable, setCudaAvailable] = useState(false)

  const [activeId, setActiveId] = useState<number | null>(null)
  const [status, setStatus] = useState<string>('idle')
  const [progress, setProgress] = useState(0)
  const [completed, setCompleted] = useState(0)
  const [total, setTotal] = useState(0)
  const [logs, setLogs] = useState<string[]>([])
  const [results, setResults] = useState<BenchmarkRow[]>([])
  const [history, setHistory] = useState<ExperimentSummary[]>([])
  const [error, setError] = useState<string | null>(null)
  const wsRef = useRef<WebSocket | null>(null)

  useEffect(() => {
    api.getPresets().then((r) => setPresets(r.presets)).catch(() => {})
    api.getHardware().then((h) => {
      if (h.gpus?.some((g) => g.cuda_available_in_torch)) setCudaAvailable(true)
    }).catch(() => {})
    api.listBenchmarks().then((r) => setHistory(r.benchmarks)).catch(() => {})
    return () => {
      wsRef.current?.close()
    }
  }, [])

  const applyPreset = (name: string) => {
    setSelectedPreset(name)
    const p = presets[name]
    if (!p) return
    if (Array.isArray(p.operations) && p.operations[0]) setOperation(String(p.operations[0]))
    if (Array.isArray(p.dimensions)) setDimensions(p.dimensions.join(','))
    if (Array.isArray(p.batch_sizes)) setBatchSizes(p.batch_sizes.join(','))
    if (Array.isArray(p.precisions) && p.precisions[0]) setPrecision(String(p.precisions[0]))
    if (typeof p.warmup_iters === 'number') setWarmup(p.warmup_iters)
    if (typeof p.measure_iters === 'number') setIters(p.measure_iters)
  }

  const loadExperimentResults = async (expId: number) => {
    const res = await api.getBenchmarkResults(expId)
    setResults((res.results as BenchmarkRow[]) || [])
    const refreshed = await api.listBenchmarks()
    setHistory(refreshed.benchmarks)
  }

  const handleStart = async (usePresetOnly: boolean) => {
    setError(null)
    setLogs([])
    setResults([])
    setProgress(0)
    try {
      const dims = dimensions.split(',').map((s) => parseInt(s.trim(), 10)).filter((n) => Number.isFinite(n) && n >= 8)
      const bs = batchSizes.split(',').map((s) => parseInt(s.trim(), 10)).filter((n) => Number.isFinite(n) && n >= 1)
      const payload = usePresetOnly
        ? {
            preset: selectedPreset,
            devices: selectedPreset === 'cpu_vs_gpu' && cudaAvailable ? ['cpu', 'cuda'] : [device],
            num_threads: threads,
          }
        : {
            name: `Custom ${operation} (${device}, ${precision})`,
            experiment_type: 'custom_benchmark',
            devices: [device],
            operations: [operation],
            dimensions: dims,
            batch_sizes: bs,
            precisions: [precision],
            contiguous_modes: contiguous === 'both' ? [true, false] : [contiguous === 'true'],
            warmup_iters: warmup,
            measure_iters: iters,
            num_threads: threads,
          }

      const resp = await api.createBenchmark(payload)
      setActiveId(resp.experiment_id)
      setTotal(resp.total_configs)
      setCompleted(0)
      setStatus('running')

      wsRef.current?.close()
      const ws = new WebSocket(api.wsUrl(resp.experiment_id))
      wsRef.current = ws
      ws.onmessage = (ev) => {
        try {
          const msg = JSON.parse(ev.data)
          if (msg.type === 'progress') {
            setCompleted(msg.completed)
            setTotal(msg.total)
            setProgress(msg.progress)
            const sp = msg.last_spec
            const line = `[${msg.completed}/${msg.total}] ${sp.operation} ${sp.device} ${sp.precision} B=${sp.batch_size} ${sp.m}x${sp.n}x${sp.k} → ${msg.last_status}${msg.last_median_ms ? ` ${msg.last_median_ms.toFixed(4)} ms` : msg.skip_reason ? ` (${msg.skip_reason})` : ''}`
            setLogs((prev) => [line, ...prev].slice(0, 80))
          } else if (msg.type === 'log' || msg.type === 'started' || msg.type === 'queued') {
            setLogs((prev) => [msg.message || JSON.stringify(msg), ...prev].slice(0, 80))
          } else if (msg.type === 'finished') {
            setStatus(msg.status)
            setProgress(1)
            ws.close()
            loadExperimentResults(resp.experiment_id)
          } else if (msg.type === 'failed' || msg.type === 'cancelled') {
            setStatus(msg.type)
            ws.close()
            loadExperimentResults(resp.experiment_id)
          }
        } catch {
          // ignore malformed frame
        }
      }
    } catch (e) {
      setError((e as Error).message)
    }
  }

  const handleCancel = async () => {
    if (!activeId) return
    await api.cancelBenchmark(activeId)
  }

  return (
    <div>
      <PageHeader
        title="Benchmark Laboratory"
        subtitle="Configure isolated sequential sweeps with warmup, randomized ordering, and raw sample capture."
        badge={<Badge tone={cudaAvailable ? 'mint' : 'blue'}>{cudaAvailable ? 'CPU + CUDA Ready' : 'CPU Only'}</Badge>}
      />

      {error && <ErrorBanner message={error} />}

      <div className="mb-6 grid grid-cols-1 gap-5 lg:grid-cols-3">
        <Card className="lg:col-span-2">
          <h2 className="mb-4 text-sm font-semibold">Sweep Configuration</h2>
          <div className="mb-4 flex flex-wrap gap-2">
            {Object.keys(presets).map((p) => (
              <button
                key={p}
                onClick={() => applyPreset(p)}
                className={`rounded-lg border px-2.5 py-1 text-xs font-medium cursor-pointer transition ${
                  selectedPreset === p
                    ? 'border-[var(--lavender)] bg-[var(--lavender-soft)] text-[var(--lavender-ink)]'
                    : 'border-[var(--border)] bg-[var(--surface-subtle)] text-[var(--text-muted)] hover:text-[var(--text)]'
                }`}
              >
                {p}
              </button>
            ))}
          </div>

          <div className="grid grid-cols-1 gap-3 sm:grid-cols-3">
            <label className="text-xs font-medium">
              <span className="mb-1 block text-[var(--text-muted)]">Operation</span>
              <select className="tf-input w-full" value={operation} onChange={(e) => setOperation(e.target.value)}>
                <option value="linear">Linear</option>
                <option value="matmul">MatMul</option>
                <option value="bmm">Batched MatMul</option>
                <option value="conv2d">Conv2D</option>
                <option value="attention">Attention (SDPA)</option>
                <option value="quantized_linear">Quantized Linear (INT8)</option>
              </select>
            </label>
            <label className="text-xs font-medium">
              <span className="mb-1 block text-[var(--text-muted)]">Device</span>
              <select className="tf-input w-full" value={device} onChange={(e) => setDevice(e.target.value)}>
                <option value="cpu">CPU</option>
                <option value="cuda" disabled={!cudaAvailable}>
                  CUDA {!cudaAvailable ? '(unavailable)' : ''}
                </option>
              </select>
            </label>
            <label className="text-xs font-medium">
              <span className="mb-1 block text-[var(--text-muted)]">Precision</span>
              <select className="tf-input w-full" value={precision} onChange={(e) => setPrecision(e.target.value)}>
                <option value="fp32">FP32</option>
                <option value="fp16">FP16</option>
                <option value="bf16">BF16</option>
                <option value="int8">INT8 (dynamic)</option>
              </select>
            </label>
          </div>

          <div className="mt-3 grid grid-cols-1 gap-3 sm:grid-cols-2">
            <label className="text-xs font-medium">
              <span className="mb-1 block text-[var(--text-muted)]">Dimensions (comma-separated)</span>
              <input className="tf-input font-mono w-full" value={dimensions} onChange={(e) => setDimensions(e.target.value)} />
            </label>
            <label className="text-xs font-medium">
              <span className="mb-1 block text-[var(--text-muted)]">Batch Sizes</span>
              <input className="tf-input font-mono w-full" value={batchSizes} onChange={(e) => setBatchSizes(e.target.value)} />
            </label>
          </div>

          <div className="mt-3 grid grid-cols-2 gap-3 sm:grid-cols-4">
            <label className="text-xs font-medium">
              <span className="mb-1 block text-[var(--text-muted)]">Warmup</span>
              <input type="number" min={1} max={100} className="tf-input font-mono w-full" value={warmup} onChange={(e) => setWarmup(Number(e.target.value))} />
            </label>
            <label className="text-xs font-medium">
              <span className="mb-1 block text-[var(--text-muted)]">Measure Iters</span>
              <input type="number" min={3} max={300} className="tf-input font-mono w-full" value={iters} onChange={(e) => setIters(Number(e.target.value))} />
            </label>
            <label className="text-xs font-medium">
              <span className="mb-1 block text-[var(--text-muted)]">CPU Threads</span>
              <input type="number" min={1} max={64} className="tf-input font-mono w-full" value={threads} onChange={(e) => setThreads(Number(e.target.value))} />
            </label>
            <label className="text-xs font-medium">
              <span className="mb-1 block text-[var(--text-muted)]">Layout</span>
              <select className="tf-input w-full" value={contiguous} onChange={(e) => setContiguous(e.target.value as 'true' | 'false' | 'both')}>
                <option value="true">Contiguous</option>
                <option value="false">Non-contiguous</option>
                <option value="both">Compare both</option>
              </select>
            </label>
          </div>

          <div className="mt-5 flex flex-wrap gap-2">
            <Button onClick={() => handleStart(false)} disabled={status === 'running'}>
              <Play className="h-4 w-4" /> Run Custom Sweep
            </Button>
            <Button variant="secondary" onClick={() => handleStart(true)} disabled={status === 'running'}>
              Run Preset “{selectedPreset}”
            </Button>
            {status === 'running' && (
              <Button variant="danger" onClick={handleCancel}>
                <Square className="h-4 w-4" /> Cancel
              </Button>
            )}
          </div>
        </Card>

        {/* Live Monitor */}
        <Card className="flex flex-col">
          <div className="mb-3 flex items-center justify-between">
            <div className="flex items-center gap-2 text-sm font-semibold">
              <Terminal className="h-4 w-4 text-[var(--lavender-ink)]" />
              Live Worker Stream
            </div>
            <Badge tone={status === 'completed' ? 'mint' : status === 'running' ? 'blue' : status === 'failed' ? 'rose' : 'neutral'}>
              {status}
            </Badge>
          </div>
          <div className="mb-2 flex justify-between font-mono text-xs text-[var(--text-muted)]">
            <span>{activeId ? `Exp #${activeId}` : 'Ready'}</span>
            <span>
              {completed}/{total} ({Math.round(progress * 100)}%)
            </span>
          </div>
          <div className="mb-3 h-2 w-full overflow-hidden rounded-full bg-[var(--surface-subtle)]">
            <div
              className="h-full rounded-full bg-[#6D4AFF] transition-all duration-200"
              style={{ width: `${Math.round(progress * 100)}%` }}
            />
          </div>
          <div className="h-56 flex-1 overflow-y-auto rounded-xl border border-[var(--border)] bg-[var(--surface-subtle)]/70 p-3 font-mono text-[11px] leading-relaxed">
            {logs.length === 0 ? (
              <span className="text-[var(--text-muted)]">Waiting for benchmark worker events...</span>
            ) : (
              logs.map((l, idx) => <div key={idx}>{l}</div>)
            )}
          </div>
          {activeId && status === 'completed' && (
            <Link to={`/alignment?exp=${activeId}`} className="mt-3 inline-flex items-center gap-1 text-xs font-medium text-[var(--lavender-ink)] hover:underline">
              Open in Alignment Explorer <ExternalLink className="h-3 w-3" />
            </Link>
          )}
        </Card>
      </div>

      {/* Results & History */}
      <div className="grid grid-cols-1 gap-5 lg:grid-cols-3">
        <Card className="lg:col-span-2">
          <h2 className="mb-3 text-sm font-semibold">Measured Results ({results.length})</h2>
          {results.length > 0 ? (
            <div className="max-h-[420px] overflow-auto">
              <table className="w-full text-left text-xs">
                <thead className="sticky top-0 bg-[var(--surface)]">
                  <tr className="border-b border-[var(--border)] text-[var(--text-muted)]">
                    <th className="py-2 pr-3 font-medium">Op</th>
                    <th className="py-2 pr-3 font-medium">Dev/Prec</th>
                    <th className="py-2 pr-3 font-medium">B</th>
                    <th className="py-2 pr-3 font-medium">M×N×K</th>
                    <th className="py-2 pr-3 font-medium">Median (ms)</th>
                    <th className="py-2 pr-3 font-medium">95% CI</th>
                    <th className="py-2 pr-3 font-medium">GFLOPS</th>
                    <th className="py-2 font-medium">Verified</th>
                  </tr>
                </thead>
                <tbody>
                  {results.slice(0, 120).map((r) => (
                    <tr key={r.config_id} className="border-b border-[var(--border)]/50 last:border-0">
                      <td className="py-2 pr-3 font-mono">{r.operation}</td>
                      <td className="py-2 pr-3 font-mono">{r.device}/{r.precision}</td>
                      <td className="py-2 pr-3 font-mono">{r.batch_size}</td>
                      <td className="py-2 pr-3 font-mono">{r.m}×{r.n}×{r.k}</td>
                      <td className="py-2 pr-3 font-mono font-medium">
                        {r.median_ms != null ? r.median_ms.toFixed(4) : r.skip_reason || r.status}
                      </td>
                      <td className="py-2 pr-3 font-mono text-[var(--text-muted)]">
                        {r.ci95_low_ms != null && r.ci95_high_ms != null
                          ? `[${r.ci95_low_ms.toFixed(3)}, ${r.ci95_high_ms.toFixed(3)}]`
                          : '—'}
                      </td>
                      <td className="py-2 pr-3 font-mono">
                        {r.effective_gflops != null ? r.effective_gflops.toFixed(1) : '—'}
                      </td>
                      <td className="py-2">
                        {r.numerical_verified === true ? (
                          <Badge tone="mint">ok</Badge>
                        ) : r.numerical_verified === false ? (
                          <Badge tone="rose">drift</Badge>
                        ) : (
                          <Badge tone="neutral">{r.status}</Badge>
                        )}
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          ) : (
            <EmptyState
              title="No active sweep selected"
              description="Run a benchmark or click a past experiment on the right to inspect its measured rows."
            />
          )}
        </Card>

        <Card>
          <h2 className="mb-3 text-sm font-semibold">Past Sweeps</h2>
          <div className="space-y-2 max-h-[420px] overflow-y-auto">
            {history.length === 0 && (
              <p className="text-xs text-[var(--text-muted)]">No completed sweeps yet.</p>
            )}
            {history.map((exp) => (
              <button
                key={exp.id}
                onClick={() => {
                  setActiveId(exp.id)
                  setStatus(exp.status)
                  loadExperimentResults(exp.id)
                }}
                className="w-full rounded-xl border border-[var(--border)] bg-[var(--surface-subtle)]/40 p-3 text-left transition hover:border-[var(--lavender)] cursor-pointer"
              >
                <div className="flex items-center justify-between gap-2">
                  <span className="truncate text-xs font-semibold">#{exp.id} {exp.name}</span>
                  <Badge tone={exp.status === 'completed' ? 'mint' : 'neutral'}>{exp.status}</Badge>
                </div>
                <div className="mt-1 font-mono text-[11px] text-[var(--text-muted)]">
                  {exp.completed_configs}/{exp.total_configs} configs
                </div>
              </button>
            ))}
          </div>
        </Card>
      </div>
    </div>
  )
}
