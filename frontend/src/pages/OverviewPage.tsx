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
import { Badge, Button, Card, EmptyState, ErrorBanner, PageHeader, StatCard, formatBytes } from '../components/ui'

export function OverviewPage() {
  const [data, setData] = useState<SystemOverview | null>(null)
  const [error, setError] = useState<string | null>(null)

  useEffect(() => {
    api.getSystem().then(setData).catch((e) => setError(e.message))
  }, [])

  const cpu = data?.environment.cpu
  const gpu = data?.environment.gpus?.[0]
  const stats = data?.stats

  return (
    <div>
      <PageHeader
        title="Overview Dashboard"
        subtitle="Empirical investigation of why smaller neural networks can sometimes execute slower than larger ones."
        badge={
          gpu?.cuda_available_in_torch ? (
            <Badge tone="mint">CUDA Enabled</Badge>
          ) : (
            <Badge tone="blue">CPU Mode</Badge>
          )
        }
        actions={
          <>
            <Link to="/benchmarks">
              <Button>
                <FlaskConical className="h-4 w-4" /> New Benchmark
              </Button>
            </Link>
            <Link to="/alignment">
              <Button variant="secondary">Alignment Explorer</Button>
            </Link>
          </>
        }
      />

      {error && <ErrorBanner message={`Unable to reach TensorFit backend: ${error}`} />}

      {/* KPI Grid — zero fabricated stats */}
      <div className="mb-6 grid grid-cols-1 gap-4 sm:grid-cols-2 xl:grid-cols-4">
        <StatCard
          label="Completed Experiments"
          value={stats ? String(stats.completed_experiments) : '—'}
          sub={stats ? `${stats.total_experiments} total recorded` : 'Loading...'}
          tone="lavender"
          icon={<Activity className="h-4 w-4" />}
        />
        <StatCard
          label="Configs Benchmarked"
          value={stats ? String(stats.benchmark_configs_tested) : '—'}
          sub="Empirical timing runs stored"
          tone="blue"
          icon={<Gauge className="h-4 w-4" />}
        />
        <StatCard
          label="Performance Inversions"
          value={stats ? String(stats.observed_inversions) : '—'}
          sub={
            stats
              ? `${stats.ci_separated_inversions} with separated 95% CIs`
              : 'Larger params/FLOPs faster'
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
              ? `Predictor R² = ${stats.latest_predictor_r2.toFixed(3)} · MdAPE ${stats.latest_predictor_mdape_pct?.toFixed(1)}%`
              : 'Train predictor after sweep'
          }
          tone="mint"
          icon={<TrendingUp className="h-4 w-4" />}
        />
      </div>

      {/* Hardware Overview */}
      <div className="mb-6 grid grid-cols-1 gap-4 lg:grid-cols-2">
        <Card>
          <div className="mb-3 flex items-center justify-between">
            <div className="flex items-center gap-2">
              <div className="rounded-xl bg-[var(--lavender-soft)] p-2 text-[var(--lavender-ink)]">
                <Cpu className="h-4 w-4" />
              </div>
              <h2 className="text-sm font-semibold">Detected Hardware</h2>
            </div>
            <Link to="/system" className="text-xs font-medium text-[var(--lavender-ink)] hover:underline">
              Full specs →
            </Link>
          </div>
          {cpu ? (
            <div className="space-y-2.5 text-xs">
              <div className="flex justify-between gap-2 border-b border-[var(--border)] pb-2">
                <span className="text-[var(--text-muted)]">CPU</span>
                <span className="font-mono text-right font-medium">{cpu.model_name || cpu.architecture}</span>
              </div>
              <div className="flex justify-between gap-2 border-b border-[var(--border)] pb-2">
                <span className="text-[var(--text-muted)]">Cores / RAM</span>
                <span className="font-mono">
                  {cpu.physical_cores ?? '?'}C / {cpu.logical_cores ?? '?'}T · {formatBytes(cpu.total_ram_bytes)}
                </span>
              </div>
              <div className="flex justify-between gap-2 border-b border-[var(--border)] pb-2">
                <span className="text-[var(--text-muted)]">SIMD Flags</span>
                <span className="font-mono text-right">{cpu.instruction_sets.slice(0, 8).join(', ') || 'None'}</span>
              </div>
              <div className="flex justify-between gap-2">
                <span className="text-[var(--text-muted)]">GPU</span>
                <span className="font-mono text-right">
                  {gpu
                    ? `${gpu.name} (${formatBytes(gpu.total_memory_bytes)} · ${gpu.cuda_available_in_torch ? 'PyTorch CUDA' : 'nvidia-smi only'})`
                    : 'None detected (CPU-only)'}
                </span>
              </div>
            </div>
          ) : (
            <p className="text-xs text-[var(--text-muted)]">Detecting system environment...</p>
          )}
        </Card>

        <Card>
          <div className="mb-3 flex items-center gap-2">
            <div className="rounded-xl bg-[var(--mint-soft)] p-2 text-[var(--mint-ink)]">
              <Sparkles className="h-4 w-4" />
            </div>
            <h2 className="text-sm font-semibold">Quick Research Presets</h2>
          </div>
          <div className="grid grid-cols-1 gap-2 sm:grid-cols-2">
            {[
              { title: 'Exp A · Alignment Cliff', desc: '63/64/65, 127/128/129, 497 vs 512', to: '/benchmarks?preset=alignment', tone: 'lavender' as const },
              { title: 'Exp B · Inversions', desc: 'Smaller params slower than larger', to: '/benchmarks?preset=inversions', tone: 'rose' as const },
              { title: 'Exp C · Batch Sensitivity', desc: 'Batch 1..128 heatmap shifts', to: '/benchmarks?preset=batch_sensitivity', tone: 'blue' as const },
              { title: 'Exp D · Precision', desc: 'FP32, FP16, BF16, dynamic INT8', to: '/benchmarks?preset=precision', tone: 'peach' as const },
            ].map((item) => (
              <Link
                key={item.title}
                to={item.to}
                className="group rounded-xl border border-[var(--border)] bg-[var(--surface-subtle)]/50 p-3 transition hover:border-[var(--lavender)]"
              >
                <div className="flex items-center justify-between">
                  <Badge tone={item.tone}>{item.title.split(' · ')[0]}</Badge>
                  <ArrowRight className="h-3.5 w-3.5 text-[var(--text-muted)] transition group-hover:translate-x-0.5" />
                </div>
                <div className="mt-2 text-xs font-semibold">{item.title.split(' · ')[1]}</div>
                <div className="mt-0.5 text-[11px] text-[var(--text-muted)]">{item.desc}</div>
              </Link>
            ))}
          </div>
        </Card>
      </div>

      {/* Recent Experiments */}
      <Card>
        <div className="mb-4 flex items-center justify-between">
          <h2 className="text-sm font-semibold">Recent Experiments</h2>
          <Link to="/workspace" className="text-xs font-medium text-[var(--lavender-ink)] hover:underline">
            View workspace →
          </Link>
        </div>
        {data && data.recent_experiments.length > 0 ? (
          <div className="overflow-x-auto">
            <table className="w-full text-left text-xs">
              <thead>
                <tr className="border-b border-[var(--border)] text-[var(--text-muted)]">
                  <th className="py-2 pr-4 font-medium">ID</th>
                  <th className="py-2 pr-4 font-medium">Experiment</th>
                  <th className="py-2 pr-4 font-medium">Status</th>
                  <th className="py-2 pr-4 font-medium">Configs</th>
                  <th className="py-2 pr-4 font-medium">Inversions</th>
                  <th className="py-2 font-medium">Max Speedup</th>
                </tr>
              </thead>
              <tbody>
                {data.recent_experiments.map((exp) => (
                  <tr key={exp.id} className="border-b border-[var(--border)]/60 last:border-0">
                    <td className="py-2.5 pr-4 font-mono">#{exp.id}</td>
                    <td className="py-2.5 pr-4 font-medium">
                      <Link to={`/alignment?exp=${exp.id}`} className="hover:underline">
                        {exp.name}
                      </Link>
                    </td>
                    <td className="py-2.5 pr-4">
                      <Badge tone={exp.status === 'completed' ? 'mint' : exp.status === 'running' ? 'blue' : exp.status === 'failed' ? 'rose' : 'neutral'}>
                        {exp.status}
                      </Badge>
                    </td>
                    <td className="py-2.5 pr-4 font-mono">
                      {exp.completed_configs}/{exp.total_configs}
                    </td>
                    <td className="py-2.5 pr-4 font-mono">{exp.inversions_count ?? 0}</td>
                    <td className="py-2.5 font-mono">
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
            description="TensorFit displays strictly measured data. Run a quick alignment sweep in the Benchmark Laboratory or via CLI (`tensorfit benchmark --preset quick`)."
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
