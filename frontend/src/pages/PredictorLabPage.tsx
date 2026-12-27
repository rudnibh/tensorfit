import { useEffect, useState } from 'react'
import {
  Bar,
  BarChart,
  CartesianGrid,
  ReferenceLine,
  ResponsiveContainer,
  Scatter,
  ScatterChart,
  Tooltip,
  XAxis,
  YAxis,
} from 'recharts'
import { Play, TrendingUp } from 'lucide-react'
import { api } from '../services/api'
import { ChartCard } from '../charts/ChartCard'
import { Badge, Button, Card, EmptyState, ErrorBanner, PageHeader } from '../components/ui'

export function PredictorLabPage() {
  const [algorithm, setAlgorithm] = useState('hist_gradient_boosting')
  const [logTarget, setLogTarget] = useState(true)
  const [training, setTraining] = useState(false)
  const [evalData, setEvalData] = useState<Record<string, unknown> | null>(null)
  const [splitTab, setSplitTab] = useState('grouped_random')
  const [error, setError] = useState<string | null>(null)

  // Live predict form
  const [pOp, setPOp] = useState('linear')
  const [pBatch, setPBatch] = useState(16)
  const [pDim, setPDim] = useState(512)
  const [predOut, setPredOut] = useState<Record<string, unknown> | null>(null)

  const refresh = () => {
    api.getPredictorEval().then(setEvalData).catch(() => {})
  }

  useEffect(() => {
    refresh()
  }, [])

  const handleTrain = async () => {
    setError(null)
    setTraining(true)
    try {
      await api.trainPredictor({ algorithm, log_target: logTarget, run_ablation: true })
      refresh()
    } catch (e) {
      setError((e as Error).message)
    } finally {
      setTraining(false)
    }
  }

  const handlePredict = async () => {
    setError(null)
    try {
      const res = await api.predictLatency({
        operation: pOp,
        batch_size: pBatch,
        m: pOp === 'linear' ? 1 : pDim,
        n: pDim,
        k: pDim,
        device: 'cpu',
        precision: 'fp32',
      })
      setPredOut(res)
    } catch (e) {
      setError((e as Error).message)
    }
  }

  const active = evalData?.active_model as Record<string, unknown> | null
  const evaluations = (evalData?.evaluations as Record<string, Record<string, unknown>>) || {}
  const activeEval = evaluations[splitTab]
  const scatter = ((activeEval?.residuals_json as Record<string, unknown>)?.points as Array<Record<string, unknown>>) || []
  const importance = Object.entries((activeEval?.feature_importance as Record<string, number>) || {})
    .slice(0, 12)
    .map(([name, val]) => ({ name, importance: val }))
  const baselines = (activeEval?.baseline_comparison as Record<string, Record<string, number>>) || {}
  const ablationObj = ((evalData?.ablation as Record<string, unknown>)?.ablations as Record<string, Record<string, unknown>>) || {}
  const ablationRows = Object.entries(ablationObj).map(([k, v]) => ({
    name: k.replace('without_', '-').replace('full_model', 'full'),
    mae_ms: Number(v.mae_ms || 0),
    delta: Number(v.delta_mae_vs_full_ms || 0),
  }))

  return (
    <div>
      <PageHeader
        title="Prediction Laboratory"
        subtitle="Leak-free latency prediction across grouped, unseen-dimension, unseen-family, and cross-hardware splits."
      />

      {error && <ErrorBanner message={error} />}

      <Card className="mb-6">
        <div className="flex flex-wrap items-end justify-between gap-4">
          <div className="flex flex-wrap items-end gap-3">
            <label className="text-xs font-medium">
              <span className="mb-1 block text-[var(--text-muted)]">Algorithm</span>
              <select className="tf-input" value={algorithm} onChange={(e) => setAlgorithm(e.target.value)}>
                <option value="hist_gradient_boosting">Histogram Gradient Boosting</option>
                <option value="random_forest">Random Forest</option>
                <option value="ridge">Ridge Regression</option>
                <option value="linear">Linear Regression</option>
              </select>
            </label>
            <label className="flex items-center gap-1.5 text-xs pb-2">
              <input type="checkbox" checked={logTarget} onChange={(e) => setLogTarget(e.target.checked)} />
              Log-transform latency
            </label>
            <Button onClick={handleTrain} disabled={training}>
              <Play className="h-4 w-4" /> {training ? 'Training & Ablating...' : 'Train Predictor'}
            </Button>
          </div>

          <div className="flex flex-wrap items-end gap-2 border-l border-[var(--border)] pl-4">
            <select className="tf-input text-xs" value={pOp} onChange={(e) => setPOp(e.target.value)}>
              <option value="linear">linear</option>
              <option value="matmul">matmul</option>
              <option value="conv2d">conv2d</option>
            </select>
            <input type="number" className="tf-input w-20 font-mono text-xs" value={pBatch} onChange={(e) => setPBatch(Number(e.target.value))} title="Batch" />
            <input type="number" className="tf-input w-20 font-mono text-xs" value={pDim} onChange={(e) => setPDim(Number(e.target.value))} title="Dim N=K" />
            <Button variant="secondary" onClick={handlePredict}>Predict</Button>
            {predOut && (
              <Badge tone="lavender" className="py-1.5 font-mono">
                {Number(predOut.predicted_latency_ms).toFixed(4)} ms
              </Badge>
            )}
          </div>
        </div>
      </Card>

      {!active ? (
        <EmptyState
          title="No trained latency predictor yet"
          description="Run at least 12 benchmark configurations in the Benchmark Lab (e.g., `predictor_dataset` or `alignment`), then click Train Predictor."
          icon={<TrendingUp className="h-5 w-5" />}
        />
      ) : (
        <div className="space-y-6">
          {Boolean(active.single_device_warning) && (
            <div className="rounded-xl border border-[var(--peach)] bg-[var(--peach-soft)] px-4 py-2.5 text-xs text-[var(--peach-ink)]">
              Single-device dataset ({String((active.device_scope as string[]).join(', '))}): cross-hardware generalization is unavailable until benchmarks from a second device are added.
            </div>
          )}

          {/* Split Selector */}
          <div className="flex flex-wrap gap-2">
            {Object.keys(evaluations).map((s) => (
              <button
                key={s}
                onClick={() => setSplitTab(s)}
                className={`rounded-xl border px-3 py-1.5 text-xs font-medium cursor-pointer ${
                  splitTab === s
                    ? 'border-[var(--lavender)] bg-[var(--lavender-soft)] text-[var(--lavender-ink)]'
                    : 'border-[var(--border)] bg-[var(--surface)] text-[var(--text-muted)]'
                }`}
              >
                {s.replace('_', ' ')}
              </button>
            ))}
          </div>

          {activeEval?.status === 'completed' ? (
            <>
              <div className="grid grid-cols-2 gap-4 sm:grid-cols-5">
                <Card><div className="text-[11px] text-[var(--text-muted)]">MAE (ms)</div><div className="mt-1 font-mono text-lg font-semibold">{Number(activeEval.mae_ms).toFixed(4)}</div></Card>
                <Card><div className="text-[11px] text-[var(--text-muted)]">RMSE (ms)</div><div className="mt-1 font-mono text-lg font-semibold">{Number(activeEval.rmse_ms).toFixed(4)}</div></Card>
                <Card><div className="text-[11px] text-[var(--text-muted)]">MdAPE (%)</div><div className="mt-1 font-mono text-lg font-semibold">{Number(activeEval.mdape_pct).toFixed(1)}%</div></Card>
                <Card><div className="text-[11px] text-[var(--text-muted)]">R² Score</div><div className="mt-1 font-mono text-lg font-semibold">{activeEval.r2_score != null ? Number(activeEval.r2_score).toFixed(3) : '—'}</div></Card>
                <Card><div className="text-[11px] text-[var(--text-muted)]">Spearman ρ</div><div className="mt-1 font-mono text-lg font-semibold">{activeEval.spearman_rho != null ? Number(activeEval.spearman_rho).toFixed(3) : '—'}</div></Card>
              </div>

              <div className="grid grid-cols-1 gap-6 lg:grid-cols-2">
                <ChartCard title="Predicted vs. Actual Latency (ms)" subtitle={String(activeEval.notes || '')} filename={`pred_vs_actual_${splitTab}`}>
                  <ResponsiveContainer width="100%" height={280}>
                    <ScatterChart margin={{ top: 10, right: 20, left: 10, bottom: 10 }}>
                      <CartesianGrid strokeDasharray="3 3" stroke="var(--border)" />
                      <XAxis type="number" dataKey="actual_ms" name="Actual (ms)" fontSize={11} stroke="var(--text-muted)" />
                      <YAxis type="number" dataKey="predicted_ms" name="Predicted (ms)" fontSize={11} stroke="var(--text-muted)" />
                      <Tooltip contentStyle={{ backgroundColor: 'var(--surface)', borderColor: 'var(--border)', borderRadius: 12, fontSize: 12 }} />
                      <Scatter data={scatter} fill="#6D4AFF" name="Configs" />
                    </ScatterChart>
                  </ResponsiveContainer>
                </ChartCard>

                <ChartCard title="Prediction Residuals (Pred − Actual ms)" subtitle="Values near zero indicate unbiased latency estimation." filename={`residuals_${splitTab}`}>
                  <ResponsiveContainer width="100%" height={280}>
                    <ScatterChart margin={{ top: 10, right: 20, left: 10, bottom: 10 }}>
                      <CartesianGrid strokeDasharray="3 3" stroke="var(--border)" />
                      <XAxis type="number" dataKey="actual_ms" name="Actual (ms)" fontSize={11} stroke="var(--text-muted)" />
                      <YAxis type="number" dataKey="residual_ms" name="Residual (ms)" fontSize={11} stroke="var(--text-muted)" />
                      <ReferenceLine y={0} stroke="#059669" strokeDasharray="4 4" />
                      <Tooltip contentStyle={{ backgroundColor: 'var(--surface)', borderColor: 'var(--border)', borderRadius: 12, fontSize: 12 }} />
                      <Scatter data={scatter} fill="#DB2777" name="Residual" />
                    </ScatterChart>
                  </ResponsiveContainer>
                </ChartCard>
              </div>

              <div className="grid grid-cols-1 gap-6 lg:grid-cols-2">
                {importance.length > 0 && (
                  <ChartCard title="Top Feature Importances" subtitle="Normalized importance scores." filename="feature_importance">
                    <ResponsiveContainer width="100%" height={280}>
                      <BarChart data={importance} layout="vertical" margin={{ top: 5, right: 20, left: 85, bottom: 5 }}>
                        <CartesianGrid strokeDasharray="3 3" stroke="var(--border)" />
                        <XAxis type="number" fontSize={10} stroke="var(--text-muted)" />
                        <YAxis type="category" dataKey="name" fontSize={10} width={80} stroke="var(--text-muted)" />
                        <Tooltip contentStyle={{ backgroundColor: 'var(--surface)', borderColor: 'var(--border)', borderRadius: 12, fontSize: 12 }} />
                        <Bar dataKey="importance" fill="#2563EB" radius={[0, 6, 6, 0]} />
                      </BarChart>
                    </ResponsiveContainer>
                  </ChartCard>
                )}

                {ablationRows.length > 0 && (
                  <ChartCard title="Experiment H — Feature Ablation (MAE ms)" subtitle="Error impact when removing each feature group." filename="feature_ablation">
                    <ResponsiveContainer width="100%" height={280}>
                      <BarChart data={ablationRows} margin={{ top: 10, right: 20, left: 10, bottom: 30 }}>
                        <CartesianGrid strokeDasharray="3 3" stroke="var(--border)" />
                        <XAxis dataKey="name" fontSize={10} angle={-20} textAnchor="end" stroke="var(--text-muted)" />
                        <YAxis fontSize={11} stroke="var(--text-muted)" />
                        <Tooltip contentStyle={{ backgroundColor: 'var(--surface)', borderColor: 'var(--border)', borderRadius: 12, fontSize: 12 }} />
                        <Bar dataKey="mae_ms" name="MAE (ms)" fill="#059669" radius={[6, 6, 0, 0]} />
                      </BarChart>
                    </ResponsiveContainer>
                  </ChartCard>
                )}
              </div>

              <Card>
                <h2 className="mb-3 text-sm font-semibold">Baseline Comparison ({splitTab})</h2>
                <div className="overflow-x-auto">
                  <table className="w-full text-left text-xs">
                    <thead>
                      <tr className="border-b border-[var(--border)] text-[var(--text-muted)]">
                        <th className="py-2 pr-3 font-medium">Model</th>
                        <th className="py-2 pr-3 font-medium">MAE (ms)</th>
                        <th className="py-2 pr-3 font-medium">RMSE (ms)</th>
                        <th className="py-2 pr-3 font-medium">MdAPE (%)</th>
                        <th className="py-2 pr-3 font-medium">R²</th>
                        <th className="py-2 font-medium">Spearman ρ</th>
                      </tr>
                    </thead>
                    <tbody>
                      <tr className="border-b border-[var(--border)]/60 bg-[var(--lavender-soft)]/30 font-semibold">
                        <td className="py-2 pr-3 font-mono">{String(active.algorithm)} (TensorFit)</td>
                        <td className="py-2 pr-3 font-mono">{Number(activeEval.mae_ms).toFixed(4)}</td>
                        <td className="py-2 pr-3 font-mono">{Number(activeEval.rmse_ms).toFixed(4)}</td>
                        <td className="py-2 pr-3 font-mono">{Number(activeEval.mdape_pct).toFixed(1)}%</td>
                        <td className="py-2 pr-3 font-mono">{activeEval.r2_score != null ? Number(activeEval.r2_score).toFixed(3) : '—'}</td>
                        <td className="py-2 font-mono">{activeEval.spearman_rho != null ? Number(activeEval.spearman_rho).toFixed(3) : '—'}</td>
                      </tr>
                      {Object.entries(baselines).map(([name, m]) => (
                        <tr key={name} className="border-b border-[var(--border)]/50 last:border-0">
                          <td className="py-2 pr-3 font-mono">{name}</td>
                          <td className="py-2 pr-3 font-mono">{Number(m.mae_ms).toFixed(4)}</td>
                          <td className="py-2 pr-3 font-mono">{Number(m.rmse_ms).toFixed(4)}</td>
                          <td className="py-2 pr-3 font-mono">{Number(m.mdape_pct).toFixed(1)}%</td>
                          <td className="py-2 pr-3 font-mono">{m.r2_score != null ? Number(m.r2_score).toFixed(3) : '—'}</td>
                          <td className="py-2 font-mono">{m.spearman_rho != null ? Number(m.spearman_rho).toFixed(3) : '—'}</td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>
              </Card>
            </>
          ) : (
            <Card>
              <p className="text-xs text-[var(--text-muted)]">{String(activeEval?.notes || 'Split unavailable.')}</p>
            </Card>
          )}
        </div>
      )}
    </div>
  )
}
