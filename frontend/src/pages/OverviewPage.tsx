import { useEffect, useState } from 'react'
import { Link } from 'react-router-dom'
import {
  Activity,
  ArrowRight,
  Cpu,
  FlaskConical,
  Gauge,
  Sparkles,
  TrendingUp,
  Zap,
} from 'lucide-react'
import { api } from '../services/api'
import type { SystemOverview } from '../types'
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
      {/* Apple-inspired Hero Section with subtle 4-color ambient mesh glow */}
      <section className="tf-card relative overflow-hidden p-7 sm:p-10">
        <div
          className="pointer-events-none absolute -top-24 -right-20 h-80 w-80 rounded-full blur-3xl opacity-[0.45] dark:opacity-[0.18]"
          style={{ background: 'linear-gradient(135deg, #F5EBEB, #E4D0D0, #D5B4B4)' }}
          aria-hidden="true"
        />
        <div
          className="pointer-events-none absolute -bottom-28 -left-16 h-72 w-72 rounded-full blur-3xl opacity-[0.35] dark:opacity-[0.16]"
          style={{ background: 'linear-gradient(135deg, #D5B4B4, #867070)' }}
          aria-hidden="true"
        />
        <div className="relative flex flex-col justify-between gap-6 lg:flex-row lg:items-end">
          <div className="max-w-2xl">
            <div className="mb-3 flex flex-wrap items-center gap-2">
              {gpu?.cuda_available_in_torch ? (
                <Badge tone="navy">CUDA Ready · {gpu.name?.replace('NVIDIA GeForce ', '')}</Badge>
              ) : (
                <Badge tone="purple">CPU Mode</Badge>
              )}
              <Badge tone="plum">Empirical Research Platform</Badge>
            </div>
            <h1 className="text-3xl font-semibold tracking-[-0.03em] text-[var(--heading)] sm:text-5xl sm:leading-[1.08]">
              Hardware-aware intelligence, measured.
            </h1>
            <p className="mt-4 max-w-xl text-sm text-[var(--text-muted)] leading-relaxed sm:text-base">
              Investigating why smaller neural networks can sometimes execute slower than larger ones—backed by isolated benchmarks, bootstrap confidence intervals, and leak-free latency prediction.
            </p>
          </div>
          <div className="flex flex-wrap items-center gap-3">
            <Link to="/benchmarks">
              <Button>
                <FlaskConical className="h-4 w-4" /> New Benchmark
              </Button>
            </Link>
            <Link to="/alignment">
              <Button variant="secondary">
                Alignment Explorer <ArrowRight className="h-4 w-4" />
              </Button>
            </Link>
          </div>
        </div>
      </section>

      {error && <ErrorBanner message={`Unable to reach TensorFit backend: ${error}`} />}

      {/* KPI Grid — zero fabricated stats */}
      <section className="grid grid-cols-1 gap-5 sm:grid-cols-2 xl:grid-cols-4">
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
              label="Completed Experiments"
              value={stats ? String(stats.completed_experiments) : '—'}
              sub={stats ? `${stats.total_experiments} total recorded` : 'Unavailable'}
              tone="navy"
              icon={<Activity className="h-4 w-4" />}
            />
            <StatCard
              label="Configs Benchmarked"
              value={stats ? String(stats.benchmark_configs_tested) : '—'}
              sub="Verified timing runs persisted"
              tone="purple"
              icon={<Gauge className="h-4 w-4" />}
            />
            <StatCard
              label="Performance Inversions"
              value={stats ? String(stats.observed_inversions) : '—'}
              sub={
                stats
                  ? `${stats.ci_separated_inversions} with separated 95% CIs`
                  : 'Larger params & FLOPs faster'
              }
              tone="rose"
              icon={<Zap className="h-4 w-4" />}
            />
            <StatCard
              label="Best Observed Speedup"
              value={
                stats?.best_validated_speedup
                  ? `${stats.best_validated_speedup.toFixed(2)}×`
                  : 'No data'
              }
              sub={
                stats?.latest_predictor_r2 != null
                  ? `Predictor R² ${stats.latest_predictor_r2.toFixed(3)} · MdAPE ${stats.latest_predictor_mdape_pct?.toFixed(1)}%`
                  : 'Train predictor after sweep'
              }
              tone="plum"
              icon={<TrendingUp className="h-4 w-4" />}
            />
          </>
        )}
      </section>

      {/* Hardware & Presets */}
      <section className="grid grid-cols-1 gap-6 lg:grid-cols-2">
        <Card interactive>
          <div className="mb-5 flex items-center justify-between">
            <div className="flex items-center gap-3">
              <div className="flex h-10 w-10 items-center justify-center rounded-2xl bg-[#867070] text-white shadow-sm">
                <Cpu className="h-4 w-4" />
              </div>
              <div>
                <h2 className="text-base font-semibold text-[var(--heading)]">Detected Hardware</h2>
                <p className="text-xs text-[var(--text-muted)]">Live environment fingerprint</p>
              </div>
            </div>
            <Link
              to="/system"
              className="rounded-full px-3 py-1.5 text-xs font-semibold text-[#867070] dark:text-[#D5B4B4] hover:bg-[#F5EBEB] dark:hover:bg-[#2D2323] transition"
            >
              Full specs →
            </Link>
          </div>
          {cpu ? (
            <div className="space-y-3 text-xs">
              <div className="flex items-center justify-between gap-4 border-b border-[var(--border)] pb-3">
                <span className="text-[var(--text-muted)]">Processor</span>
                <span className="font-mono text-right font-medium text-[var(--heading)]">
                  {cpu.model_name || cpu.architecture}
                </span>
              </div>
              <div className="flex items-center justify-between gap-4 border-b border-[var(--border)] pb-3">
                <span className="text-[var(--text-muted)]">Cores & RAM</span>
                <span className="font-mono">
                  {cpu.physical_cores ?? '?'}C / {cpu.logical_cores ?? '?'}T · {formatBytes(cpu.total_ram_bytes)}
                </span>
              </div>
              <div className="flex items-center justify-between gap-4 border-b border-[var(--border)] pb-3">
                <span className="text-[var(--text-muted)]">SIMD Extensions</span>
                <span className="font-mono text-right">
                  {cpu.instruction_sets.slice(0, 7).join(', ') || 'None'}
                </span>
              </div>
              <div className="flex items-center justify-between gap-4">
                <span className="text-[var(--text-muted)]">Accelerator</span>
                <span className="font-mono text-right">
                  {gpu
                    ? `${gpu.name} (${formatBytes(gpu.total_memory_bytes)})`
                    : 'None detected (CPU-only)'}
                </span>
              </div>
            </div>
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

        <Card interactive>
          <div className="mb-5 flex items-center gap-3">
            <div
              className="flex h-10 w-10 items-center justify-center rounded-2xl text-white shadow-sm"
              style={{ background: 'linear-gradient(135deg, #867070, #D5B4B4)' }}
            >
              <Sparkles className="h-4 w-4" />
            </div>
            <div>
              <h2 className="text-base font-semibold text-[var(--heading)]">Research Presets</h2>
              <p className="text-xs text-[var(--text-muted)]">One-click reproducible suites</p>
            </div>
          </div>
          <div className="grid grid-cols-1 gap-3 sm:grid-cols-2">
            {[
              { code: 'Exp A', title: 'Alignment Cliff', desc: '63/64/65, 127/128/129, 497 vs 512', to: '/benchmarks?preset=alignment', tone: 'navy' as const },
              { code: 'Exp B', title: 'Inversions', desc: 'Smaller params slower than larger', to: '/benchmarks?preset=inversions', tone: 'rose' as const },
              { code: 'Exp C', title: 'Batch Sensitivity', desc: 'Batch 1..128 regime shifts', to: '/benchmarks?preset=batch_sensitivity', tone: 'purple' as const },
              { code: 'Exp D', title: 'Precision', desc: 'FP32, FP16, BF16, dynamic INT8', to: '/benchmarks?preset=precision', tone: 'plum' as const },
            ].map((item) => (
              <Link
                key={item.code}
                to={item.to}
                className="group rounded-2xl border border-[var(--border)] bg-[var(--surface-subtle)] p-4 transition-all duration-200 hover:-translate-y-0.5 hover:border-[#D5B4B4] hover:shadow-md"
              >
                <div className="flex items-center justify-between">
                  <Badge tone={item.tone}>{item.code}</Badge>
                  <ArrowRight className="h-3.5 w-3.5 text-[var(--text-muted)] transition-transform duration-200 group-hover:translate-x-0.5 group-hover:text-[#867070]" />
                </div>
                <div className="mt-2.5 text-sm font-semibold text-[var(--heading)]">{item.title}</div>
                <div className="mt-0.5 text-xs text-[var(--text-muted)]">{item.desc}</div>
              </Link>
            ))}
          </div>
        </Card>
      </section>

      {/* Recent Experiments */}
      <Card>
        <div className="mb-5 flex items-center justify-between">
          <div>
            <h2 className="text-base font-semibold text-[var(--heading)]">Recent Experiments</h2>
            <p className="text-xs text-[var(--text-muted)]">Click any completed sweep to inspect alignment cliffs</p>
          </div>
          <Link
            to="/workspace"
            className="rounded-full px-3 py-1.5 text-xs font-semibold text-[#867070] dark:text-[#D5B4B4] hover:bg-[#F5EBEB] dark:hover:bg-[#2D2323] transition"
          >
            View workspace →
          </Link>
        </div>
        {data && data.recent_experiments.length > 0 ? (
          <div className="overflow-x-auto">
            <table className="w-full text-left text-xs">
              <thead>
                <tr className="border-b border-[var(--border)] text-[11px] uppercase tracking-wider text-[var(--text-muted)]">
                  <th className="py-3 pr-4 font-semibold">ID</th>
                  <th className="py-3 pr-4 font-semibold">Experiment</th>
                  <th className="py-3 pr-4 font-semibold">Status</th>
                  <th className="py-3 pr-4 font-semibold">Configs</th>
                  <th className="py-3 pr-4 font-semibold">Inversions</th>
                  <th className="py-3 font-semibold">Max Speedup</th>
                </tr>
              </thead>
              <tbody>
                {data.recent_experiments.map((exp) => (
                  <tr
                    key={exp.id}
                    className="border-b border-[var(--border)]/70 last:border-0 transition-colors hover:bg-[var(--surface-subtle)]"
                  >
                    <td className="py-3.5 pr-4 font-mono text-[var(--text-muted)]">#{exp.id}</td>
                    <td className="py-3.5 pr-4 font-semibold text-[var(--heading)]">
                      <Link to={`/alignment?exp=${exp.id}`} className="hover:text-[#867070] transition">
                        {exp.name}
                      </Link>
                    </td>
                    <td className="py-3.5 pr-4">
                      <Badge
                        tone={
                          exp.status === 'completed'
                            ? 'navy'
                            : exp.status === 'running'
                            ? 'purple'
                            : exp.status === 'failed'
                            ? 'rose'
                            : 'neutral'
                        }
                      >
                        {exp.status}
                      </Badge>
                    </td>
                    <td className="py-3.5 pr-4 font-mono">
                      {exp.completed_configs}/{exp.total_configs}
                    </td>
                    <td className="py-3.5 pr-4 font-mono">{exp.inversions_count ?? 0}</td>
                    <td className="py-3.5 font-mono font-semibold text-[#867070] dark:text-[#D5B4B4]">
                      {exp.max_inversion_speedup ? `${exp.max_inversion_speedup.toFixed(3)}×` : '—'}
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        ) : (
          <EmptyState
            title="No experiments recorded yet"
            description="TensorFit displays strictly measured data. Run a quick alignment sweep in the Benchmark Lab or via CLI (tensorfit benchmark --preset quick)."
            icon={<FlaskConical className="h-5 w-5" />}
            action={
              <Link to="/benchmarks?preset=quick">
                <Button>Run Quick Sweep</Button>
              </Link>
            }
          />
        )}
      </Card>
    </div>
  )
}
