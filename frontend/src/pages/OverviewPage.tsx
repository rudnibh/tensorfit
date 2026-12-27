import { useEffect, useState } from 'react'
import { Link } from 'react-router-dom'
import { api } from '../services/api'
import type { SystemOverview } from '../types'
import { ArrowRightMark } from '../components/Icons'
import {
  Badge,
  Button,
  Card,
  EmptyState,
  ErrorBanner,
  SkeletonCard,
  StatCard,
  formatBytes,
} from '../components/ui'

export function OverviewPage() {
  const [data, setData] = useState<SystemOverview | null>(null)
  const [loading, setLoading] = useState(true)
  const [error, setError] = useState<string | null>(null)

  useEffect(() => {
    api
      .getSystem()
      .then(setData)
      .catch((e) => setError(e.message))
      .finally(() => setLoading(false))
  }, [])

  const cpu = data?.environment.cpu
  const gpu = data?.environment.gpus?.[0]
  const stats = data?.stats

  return (
    <div className="space-y-8">
      {/* Quiet editorial intro — no glow blobs, no marketing slogans */}
      <section className="pb-7 border-b border-[var(--border)] flex flex-col justify-between gap-6 lg:flex-row lg:items-end">
        <div className="max-w-2xl">
          <div className="mb-3 flex flex-wrap items-center gap-2 font-mono text-[11px] text-[var(--text-muted)]">
            <span>{gpu?.cuda_available_in_torch ? `CUDA · ${gpu.name}` : 'CPU only'}</span>
            <span>·</span>
            <span>{data?.environment.software.pytorch_version ? `PyTorch ${data.environment.software.pytorch_version}` : 'PyTorch'}</span>
          </div>
          <h1 className="font-serif-display text-4xl sm:text-[2.85rem] font-normal text-[var(--heading)] leading-[1.12]">
            Why are smaller neural networks sometimes slower?
          </h1>
          <p className="mt-3.5 max-w-xl text-sm sm:text-[0.95rem] text-[var(--text-muted)] leading-relaxed">
            A workbench for measuring tensor alignment cliffs, batch-size crossovers, layer timings, and latency predictors on your own machine.
          </p>
        </div>
        <div className="flex flex-wrap items-center gap-2.5">
          <Link to="/benchmarks">
            <Button>Run benchmark</Button>
          </Link>
          <Link to="/alignment">
            <Button variant="secondary">
              Explore alignment <ArrowRightMark />
            </Button>
          </Link>
        </div>
      </section>

      {error && <ErrorBanner message={`Unable to reach TensorFit backend: ${error}`} />}

      {/* Summary metrics */}
      <section className="grid grid-cols-2 gap-4 xl:grid-cols-4">
        {loading ? (
          <>
            <SkeletonCard />
            <SkeletonCard />
            <SkeletonCard />
            <SkeletonCard />
          </>
        ) : (
          <>
            <StatCard
              label="Experiments"
              value={stats ? String(stats.completed_experiments) : '—'}
              sub={stats ? `${stats.total_experiments} recorded in DB` : 'Unavailable'}
            />
            <StatCard
              label="Configs run"
              value={stats ? String(stats.benchmark_configs_tested) : '—'}
              sub="Across CPU and GPU sweeps"
            />
            <StatCard
              label="Inversions"
              value={stats ? String(stats.observed_inversions) : '—'}
              sub={
                stats
                  ? `${stats.ci_separated_inversions} with separated 95% CIs`
                  : 'Larger dim ran faster'
              }
            />
            <StatCard
              label="Top speedup"
              value={
                stats?.best_validated_speedup
                  ? `${stats.best_validated_speedup.toFixed(2)}×`
                  : 'No data'
              }
              sub={
                stats?.latest_predictor_r2 != null
                  ? `Predictor R² ${stats.latest_predictor_r2.toFixed(3)} · MdAPE ${stats.latest_predictor_mdape_pct?.toFixed(1)}%`
                  : 'No predictor trained'
              }
            />
          </>
        )}
      </section>

      {/* Two-column lab notebook layout */}
      <section className="grid grid-cols-1 gap-6 lg:grid-cols-5">
        <Card className="lg:col-span-2">
          <div className="mb-4 flex items-center justify-between">
            <h2 className="font-serif-display text-xl text-[var(--heading)]">Machine</h2>
            <Link to="/system" className="text-xs font-medium text-[#867070] dark:text-[#D5B4B4] hover:underline">
              Details
            </Link>
          </div>
          {cpu ? (
            <dl className="divide-y divide-[var(--border)] text-xs">
              <div className="flex justify-between gap-4 py-2.5">
                <dt className="text-[var(--text-muted)]">CPU</dt>
                <dd className="font-mono text-right text-[var(--heading)]">{cpu.model_name || cpu.architecture}</dd>
              </div>
              <div className="flex justify-between gap-4 py-2.5">
                <dt className="text-[var(--text-muted)]">Cores / RAM</dt>
                <dd className="font-mono">
                  {cpu.physical_cores ?? '?'}C / {cpu.logical_cores ?? '?'}T · {formatBytes(cpu.total_ram_bytes)}
                </dd>
              </div>
              <div className="flex justify-between gap-4 py-2.5">
                <dt className="text-[var(--text-muted)]">Caches</dt>
                <dd className="font-mono text-right">
                  {cpu.cache_sizes.L1_Data || '?'} / {cpu.cache_sizes.L2_Unified || '?'} / {cpu.cache_sizes.L3_Unified || '?'}
                </dd>
              </div>
              <div className="flex justify-between gap-4 py-2.5">
                <dt className="text-[var(--text-muted)]">GPU</dt>
                <dd className="font-mono text-right">
                  {gpu ? `${gpu.name} (${formatBytes(gpu.total_memory_bytes)})` : 'None'}
                </dd>
              </div>
              <div className="flex justify-between gap-4 py-2.5">
                <dt className="text-[var(--text-muted)]">BLAS</dt>
                <dd className="font-mono text-right">{cpu.blas_backend || 'Unavailable'}</dd>
              </div>
            </dl>
          ) : loading ? (
            <div className="space-y-3">
              <div className="tf-skeleton h-4 w-full" />
              <div className="tf-skeleton h-4 w-4/5" />
              <div className="tf-skeleton h-4 w-3/5" />
            </div>
          ) : (
            <p className="text-xs text-[var(--text-muted)]">Hardware snapshot unavailable.</p>
          )}
        </Card>

        <Card className="lg:col-span-3">
          <div className="mb-4 flex items-center justify-between">
            <h2 className="font-serif-display text-xl text-[var(--heading)]">Experiment presets</h2>
            <Link to="/benchmarks" className="text-xs font-medium text-[#867070] dark:text-[#D5B4B4] hover:underline">
              Custom sweep
            </Link>
          </div>
          <div className="divide-y divide-[var(--border)]">
            {[
              { code: 'A', title: 'Alignment cliff', desc: 'Neighbors around 64, 128, 256, and 512 (including 497 vs 512)', to: '/benchmarks?preset=alignment' },
              { code: 'B', title: 'Performance inversions', desc: 'Cases where larger params and FLOPs finish faster', to: '/benchmarks?preset=inversions' },
              { code: 'C', title: 'Batch size sensitivity', desc: 'How optimal layer widths shift from batch 1 to 128', to: '/benchmarks?preset=batch_sensitivity' },
              { code: 'D', title: 'Numerical precision', desc: 'FP32, FP16, BF16, and dynamic INT8 linear kernels', to: '/benchmarks?preset=precision' },
            ].map((item) => (
              <Link
                key={item.code}
                to={item.to}
                className="group flex items-center justify-between gap-4 py-3.5 transition-colors hover:bg-[#F5EBEB]/45 dark:hover:bg-[#282020]/50 px-2 -mx-2 rounded-md"
              >
                <div className="flex items-baseline gap-3.5 min-w-0">
                  <span className="font-mono text-xs font-medium text-[#867070] dark:text-[#D5B4B4] w-5 shrink-0">
                    {item.code}.
                  </span>
                  <div className="min-w-0">
                    <div className="text-sm font-medium text-[var(--heading)]">{item.title}</div>
                    <div className="text-xs text-[var(--text-muted)] truncate">{item.desc}</div>
                  </div>
                </div>
                <ArrowRightMark className="h-3.5 w-3.5 shrink-0 text-[var(--text-muted)] transition-transform group-hover:translate-x-0.5 group-hover:text-[#867070]" />
              </Link>
            ))}
          </div>
        </Card>
      </section>

      {/* Recent experiments ledger */}
      <Card>
        <div className="mb-4 flex items-center justify-between">
          <h2 className="font-serif-display text-xl text-[var(--heading)]">Recent runs</h2>
          <Link to="/workspace" className="text-xs font-medium text-[#867070] dark:text-[#D5B4B4] hover:underline">
            All experiments
          </Link>
        </div>
        {data && data.recent_experiments.length > 0 ? (
          <div className="overflow-x-auto">
            <table className="w-full text-left text-xs">
              <thead>
                <tr className="border-b border-[var(--border)] text-[11px] uppercase tracking-wider text-[var(--text-muted)]">
                  <th className="py-2.5 pr-4 font-medium">Run</th>
                  <th className="py-2.5 pr-4 font-medium">Experiment</th>
                  <th className="py-2.5 pr-4 font-medium">Status</th>
                  <th className="py-2.5 pr-4 font-medium text-right">Configs</th>
                  <th className="py-2.5 pr-4 font-medium text-right">Inversions</th>
                  <th className="py-2.5 font-medium text-right">Max speedup</th>
                </tr>
              </thead>
              <tbody>
                {data.recent_experiments.map((exp) => (
                  <tr
                    key={exp.id}
                    className="border-b border-[var(--border)]/60 last:border-0 hover:bg-[#F5EBEB]/40 dark:hover:bg-[#282020]/50"
                  >
                    <td className="py-3 pr-4 font-mono text-[var(--text-muted)]">#{exp.id}</td>
                    <td className="py-3 pr-4 font-medium text-[var(--heading)]">
                      <Link to={`/alignment?exp=${exp.id}`} className="hover:underline">
                        {exp.name}
                      </Link>
                    </td>
                    <td className="py-3 pr-4">
                      <Badge tone={exp.status === 'completed' ? 'taupe' : exp.status === 'failed' ? 'rose' : 'porcelain'}>
                        {exp.status}
                      </Badge>
                    </td>
                    <td className="py-3 pr-4 text-right font-mono tabular-nums">
                      {exp.completed_configs}/{exp.total_configs}
                    </td>
                    <td className="py-3 pr-4 text-right font-mono tabular-nums">
                      {exp.inversions_count ?? 0}
                    </td>
                    <td className="py-3 text-right font-mono font-medium tabular-nums text-[var(--heading)]">
                      {exp.max_inversion_speedup ? `${exp.max_inversion_speedup.toFixed(3)}×` : '—'}
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        ) : (
          <EmptyState
            title="No runs yet"
            description="Run a sweep from the Benchmark Lab or via CLI (tensorfit benchmark --preset quick)."
            action={
              <Link to="/benchmarks?preset=quick">
                <Button>Start quick sweep</Button>
              </Link>
            }
          />
        )}
      </Card>
    </div>
  )
}
