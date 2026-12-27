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
import { ScatterMark } from '../components/Icons'
import { Play } from 'lucide-react'
import { api } from '../services/api'
import { ChartCard } from '../charts/ChartCard'
import { Badge, Button, Card, EmptyState, ErrorBanner, PageHeader, SegmentedControl, StatCard } from '../components/ui'

export function PredictorLabPage() {
  const [algorithm, setAlgorithm] = useState('hist_gradient_boosting')
  const [logTarget, setLogTarget] = useState(true)
  const [training, setTraining] = useState(false)
  const [evalData, setEvalData] = useState<Record<string, unknown> | null>(null)
  const [splitTab, setSplitTab] = useState('grouped_random')
  const [error, setError] = useState<string | null>(null)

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
  const maxAxisMs = scatter.length
    ? Math.max(...scatter.map((p) => Math.max(Number(p.actual_ms || 0), Number(p.predicted_ms || 0))))
    : 1
  const importance = Object.entries((activeEval?.feature_importance as Record<string, number>) || {})
    .slice(0, 12)
    .map(([name, val]) => ({ name, importance: val }))
  const baselines = (activeEval?.baseline_comparison as Record<string, Record<string, number>>) || {}
  const ablationObj = ((evalData?.ablation as Record<string, unknown>)?.ablations as Record<string, Record<string, unknown>>) || {}
  const ablationRows = Object.entries(ablationObj).map(([k, v]) => ({
    name: k.replace('without_', '−').replace('full_model', 'full'),
    mae_ms: Number(v.mae_ms || 0),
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
              <span className="mb-1.5 block text-[var(--text-muted)]">Algorithm</span>
              <select className="tf-input" value={algorithm} onChange={(e) => setAlgorithm(e.target.value)}>
                <option value="hist_gradient_boosting">Histogram Gradient Boosting</option>
                <option value="random_forest">Random Forest</option>
                <option value="ridge">Ridge Regression</option>
                <option value="linear">Linear Regression</option>
              </select>
            </label>
            <label className="flex items-center gap-2 pb-2.5 text-xs font-medium">
              <input type="checkbox" className="accent-[#867070]" checked={logTarget} onChange={(e) => setLogTarget(e.target.checked)} />
              Log-transform latency
            </label>
            <Button onClick={handleTrain} disabled={training}>
              <Play className="h-4 w-4" /> {training ? 'Training & Ablating...' : 'Train Predictor'}
            </Button>
          </div>

          <div className="flex flex-wrap items-end gap-2 border-l border-[var(--border)] pl-4">
            <label className="text-[11px] text-[var(--text-muted)]">
              <span className="mb-1 block">Op</span>
              <select className="tf-input text-xs" value={pOp} onChange={(e) => setPOp(e.target.value)}>
                <option value="linear">linear</option>
                <option value="matmul">matmul</option>
                <option value="conv2d">conv2d</option>
              </select>
            </label>
            <label className="text-[11px] text-[var(--text-muted)]">
              <span className="mb-1 block">Batch</span>
              <input type="number" className="tf-input w-18 font-mono text-xs" value={pBatch} onChange={(e) => setPBatch(Number(e.target.value))} />
            </label>
            <label className="text-[11px] text-[var(--text-muted)]">
              <span className="mb-1 block">Dim</span>
              <input type="number" className="tf-input w-20 font-mono text-xs" value={pDim} onChange={(e) => setPDim(Number(e.target.value))} />
            </label>
            <Button variant="navy" onClick={handlePredict}>Predict</Button>
            {predOut && (
              <Badge tone="rose" className="py-1.5 px-3 font-mono">
                {Number(predOut.predicted_latency_ms).toFixed(4)} ms
              </Badge>
            )}
          </div>
        </div>
      </Card>

      {!active ? (
        <EmptyState
          title="No trained latency predictor yet"
          description="Run at least 12 benchmark configurations in the Benchmark Lab, then click Train Predictor."
          icon={<ScatterMark className="h-6 w-6" />}
        />
      ) : (
        <div className="space-y-6">
          {Boolean(active.single_device_warning) && (
            <div className="rounded-2xl border border-[#D5B4B4] bg-[#F5EBEB] dark:bg-[#2D2323] dark:border-[#E4D0D0]/20 px-4 py-3 text-xs text-[#5C4949] dark:text-[#F5EBEB]">
              Single-device dataset ({(active.device_scope as string[]).join(', ')}): cross-hardware generalization is unavailable until benchmarks from a second device are added.
            </div>
          )}

          {Object.keys(evaluations).length > 0 && (
            <SegmentedControl
              value={splitTab}
              onChange={setSplitTab}
              options={Object.keys(evaluations).map((s) => ({
                value: s,
                label: s.replace('_', ' '),
              }))}
            />
          )}

          {activeEval?.status === 'completed' ? (
            <>
              <div className="grid grid-cols-2 gap-4 lg:grid-cols-5">
                <StatCard label="MAE (ms)" value={Number(activeEval.mae_ms).toFixed(4)} tone="navy" />
                <StatCard label="RMSE (ms)" value={Number(activeEval.rmse_ms).toFixed(4)} tone="purple" />
                <StatCard label="MdAPE" value={`${Number(activeEval.mdape_pct).toFixed(1)}%`} tone="plum" />
                <StatCard label="R² Score" value={activeEval.r2_score != null ? Number(activeEval.r2_score).toFixed(3) : '—'} tone="rose" />
                <StatCard label="Spearman ρ" value={activeEval.spearman_rho != null ? Number(activeEval.spearman_rho).toFixed(3) : '—'} tone="navy" />
              </div>

              <div className="grid grid-cols-1 gap-6 lg:grid-cols-2">
                <ChartCard title="Predicted vs. Actual Latency" subtitle="Dashed diagonal marks exact agreement (y = x)." filename={`pred_vs_actual_${splitTab}`}>
                  <ResponsiveContainer width="100%" height={290}>
                    <ScatterChart margin={{ top: 10, right: 20, left: 10, bottom: 20 }}>
                      <CartesianGrid strokeDasharray="3 3" stroke="var(--border)" />
                      <XAxis type="number" dataKey="actual_ms" domain={[0, Math.ceil(maxAxisMs)]} name="Actual (ms)" fontSize={11} stroke="var(--text-muted)" label={{ value: 'Actual (ms)', position: 'insideBottom', offset: -12, fontSize: 11, fill: 'var(--text-muted)' }} />
                      <YAxis type="number" dataKey="predicted_ms" domain={[0, Math.ceil(maxAxisMs)]} name="Predicted (ms)" fontSize={11} stroke="var(--text-muted)" label={{ value: 'Predicted (ms)', angle: -90, position: 'insideLeft', fontSize: 11, fill: 'var(--text-muted)' }} />
                      <ReferenceLine segment={[{ x: 0, y: 0 }, { x: Math.ceil(maxAxisMs), y: Math.ceil(maxAxisMs) }]} stroke="#867070" strokeDasharray="4 4" />
                      <Tooltip contentStyle={{ backgroundColor: 'var(--surface)', borderColor: 'var(--border-strong)', borderRadius: 10, fontSize: 12 }} />
                      <Scatter data={scatter} fill="#867070" name="Configs" />
                    </ScatterChart>
                  </ResponsiveContainer>
                </ChartCard>

                <ChartCard title="Prediction Residuals" subtitle="Predicted minus actual latency (ms); zero is unbiased." filename={`residuals_${splitTab}`}>
                  <ResponsiveContainer width="100%" height={290}>
                    <ScatterChart margin={{ top: 10, right: 20, left: 10, bottom: 20 }}>
                      <CartesianGrid strokeDasharray="3 3" stroke="var(--border)" />
                      <XAxis type="number" dataKey="actual_ms" domain={[0, Math.ceil(maxAxisMs)]} name="Actual (ms)" fontSize={11} stroke="var(--text-muted)" label={{ value: 'Actual (ms)', position: 'insideBottom', offset: -12, fontSize: 11, fill: 'var(--text-muted)' }} />
                      <YAxis type="number" dataKey="residual_ms" name="Residual (ms)" fontSize={11} stroke="var(--text-muted)" label={{ value: 'Pred − Actual (ms)', angle: -90, position: 'insideLeft', fontSize: 11, fill: 'var(--text-muted)' }} />
                      <ReferenceLine y={0} stroke="#867070" strokeDasharray="4 4" />
                      <Tooltip contentStyle={{ backgroundColor: 'var(--surface)', borderColor: 'var(--border-strong)', borderRadius: 10, fontSize: 12 }} />
                      <Scatter data={scatter} fill="#D5B4B4" name="Residual" />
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
                        <Tooltip contentStyle={{ backgroundColor: 'var(--surface-solid)', borderColor: 'var(--border-strong)', borderRadius: 14, fontSize: 12 }} />
                        <Bar dataKey="importance" fill="#867070" radius={[0, 8, 8, 0]} />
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
                        <Tooltip contentStyle={{ backgroundColor: 'var(--surface-solid)', borderColor: 'var(--border-strong)', borderRadius: 14, fontSize: 12 }} />
                        <Bar dataKey="mae_ms" name="MAE (ms)" fill="#D5B4B4" radius={[8, 8, 0, 0]} />
                      </BarChart>
                    </ResponsiveContainer>
                  </ChartCard>
                )}
              </div>

              <Card>
                <h2 className="mb-4 text-base font-semibold text-[var(--heading)]">Baseline Comparison ({splitTab})</h2>
                <div className="overflow-x-auto">
                  <table className="w-full text-left text-xs">
                    <thead>
                      <tr className="border-b border-[var(--border)] text-[11px] uppercase tracking-wider text-[var(--text-muted)]">
                        <th className="py-2.5 pr-3 font-semibold">Model</th>
                        <th className="py-2.5 pr-3 font-semibold">MAE (ms)</th>
                        <th className="py-2.5 pr-3 font-semibold">RMSE (ms)</th>
                        <th className="py-2.5 pr-3 font-semibold">MdAPE (%)</th>
                        <th className="py-2.5 pr-3 font-semibold">R²</th>
                        <th className="py-2.5 font-semibold">Spearman ρ</th>
                      </tr>
                    </thead>
                    <tbody>
                      <tr className="border-b border-[var(--border)]/60 bg-[#F5EBEB] dark:bg-[#2D2323] font-semibold">
                        <td className="py-3 pr-3 font-mono text-[var(--heading)]">{String(active.algorithm)} (TensorFit)</td>
                        <td className="py-3 pr-3 font-mono">{Number(activeEval.mae_ms).toFixed(4)}</td>
                        <td className="py-3 pr-3 font-mono">{Number(activeEval.rmse_ms).toFixed(4)}</td>
                        <td className="py-3 pr-3 font-mono">{Number(activeEval.mdape_pct).toFixed(1)}%</td>
                        <td className="py-3 pr-3 font-mono text-[#867070] dark:text-[#D5B4B4]">{activeEval.r2_score != null ? Number(activeEval.r2_score).toFixed(3) : '—'}</td>
                        <td className="py-3 font-mono">{activeEval.spearman_rho != null ? Number(activeEval.spearman_rho).toFixed(3) : '—'}</td>
                      </tr>
                      {Object.entries(baselines).map(([name, m]) => (
                        <tr key={name} className="border-b border-[var(--border)]/60 last:border-0 hover:bg-[var(--surface-subtle)]">
                          <td className="py-2.5 pr-3 font-mono">{name}</td>
                          <td className="py-2.5 pr-3 font-mono">{Number(m.mae_ms).toFixed(4)}</td>
                          <td className="py-2.5 pr-3 font-mono">{Number(m.rmse_ms).toFixed(4)}</td>
                          <td className="py-2.5 pr-3 font-mono">{Number(m.mdape_pct).toFixed(1)}%</td>
                          <td className="py-2.5 pr-3 font-mono">{m.r2_score != null ? Number(m.r2_score).toFixed(3) : '—'}</td>
                          <td className="py-2.5 font-mono">{m.spearman_rho != null ? Number(m.spearman_rho).toFixed(3) : '—'}</td>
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
