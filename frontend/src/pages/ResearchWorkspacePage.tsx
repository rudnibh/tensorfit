import { useEffect, useState } from 'react'
import { DieMark, NotebookMark } from '../components/Icons'
import { Download, Play, Plus } from 'lucide-react'
import { api } from '../services/api'
import type { ExperimentSummary } from '../types'
import { Badge, Button, Card, ErrorBanner, PageHeader } from '../components/ui'

export function ResearchWorkspacePage() {
  const [experiments, setExperiments] = useState<ExperimentSummary[]>([])
  const [notes, setNotes] = useState<Array<Record<string, unknown>>>([])
  const [title, setTitle] = useState('')
  const [hypothesis, setHypothesis] = useState('')
  const [content, setContent] = useState('')
  const [noteExpId, setNoteExpId] = useState<string>('')
  const [runtimeRes, setRuntimeRes] = useState<Record<string, unknown> | null>(null)
  const [nativeRes, setNativeRes] = useState<Record<string, unknown> | null>(null)
  const [busy, setBusy] = useState<string | null>(null)
  const [error, setError] = useState<string | null>(null)

  const load = () => {
    api.listExperiments().then((r) => {
      setExperiments(r.experiments)
      setNotes(r.notes)
    }).catch((e) => setError(e.message))
  }

  useEffect(() => {
    load()
  }, [])

  const handleSaveNote = async () => {
    if (!title.trim() || !content.trim()) return
    setError(null)
    try {
      await api.createNote({
        experiment_id: noteExpId ? Number(noteExpId) : null,
        title,
        hypothesis: hypothesis || null,
        content,
        category: 'observation',
      })
      setTitle('')
      setHypothesis('')
      setContent('')
      load()
    } catch (e) {
      setError((e as Error).message)
    }
  }

  const runRuntimeCompare = async () => {
    setError(null)
    setBusy('runtime')
    try {
      const res = await api.compareRuntimes({ model_name: 'mlp', batch_size: 16, device: 'cpu' })
      setRuntimeRes(res)
    } catch (e) {
      setError((e as Error).message)
    } finally {
      setBusy(null)
    }
  }

  const runNativeCpp = async () => {
    setError(null)
    setBusy('native')
    try {
      const res = await api.runNativeBench({ m: 256, n: 256, k: 256, iters: 8 })
      setNativeRes(res)
    } catch (e) {
      setError((e as Error).message)
    } finally {
      setBusy(null)
    }
  }

  return (
    <div>
      <PageHeader
        title="Research Workspace"
        subtitle="Track hypotheses, run Runtime (Exp I) and native C++ comparisons, and export reproducible manifests."
      />

      {error && <ErrorBanner message={error} />}

      <div className="mb-6 grid grid-cols-1 gap-6 lg:grid-cols-2">
        <Card interactive>
          <div className="mb-3 flex flex-wrap items-center justify-between gap-2">
            <h2 className="text-base font-semibold text-[var(--heading)]">Experiment I — Runtime Comparison</h2>
            <Button variant="secondary" onClick={runRuntimeCompare} disabled={busy === 'runtime'}>
              <Play className="h-3.5 w-3.5" /> {busy === 'runtime' ? 'Running...' : 'Compare'}
            </Button>
          </div>
          <p className="mb-4 text-xs text-[var(--text-muted)]">
            Compares PyTorch eager, <code className="font-mono">torch.compile</code>, and ONNX Runtime, separating compile/init overhead from steady-state latency.
          </p>
          {runtimeRes && (
            <table className="w-full text-left text-xs">
              <thead>
                <tr className="border-b border-[var(--border)] text-[11px] uppercase tracking-wider text-[var(--text-muted)]">
                  <th className="py-2 pr-2 font-semibold">Backend</th>
                  <th className="py-2 pr-2 font-semibold">Init/Compile</th>
                  <th className="py-2 pr-2 font-semibold">Steady Median</th>
                  <th className="py-2 font-semibold">Status</th>
                </tr>
              </thead>
              <tbody>
                {((runtimeRes.runtimes as Array<Record<string, unknown>>) || []).map((r) => (
                  <tr key={String(r.backend)} className="border-b border-[var(--border)]/60 last:border-0">
                    <td className="py-2.5 pr-2 font-mono">{String(r.backend)}</td>
                    <td className="py-2.5 pr-2 font-mono">
                      {r.init_or_compile_ms != null ? `${Number(r.init_or_compile_ms).toFixed(1)} ms` : '—'}
                    </td>
                    <td className="py-2.5 pr-2 font-mono font-semibold text-[var(--heading)]">
                      {r.summary ? `${Number((r.summary as Record<string, unknown>).median_ms).toFixed(4)} ms` : '—'}
                    </td>
                    <td className="py-2.5">
                      <Badge tone={r.status === 'completed' ? 'navy' : 'plum'}>{String(r.status)}</Badge>
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          )}
        </Card>

        <Card interactive>
          <div className="mb-3 flex flex-wrap items-center justify-between gap-2">
            <h2 className="flex items-center gap-2 text-base font-semibold text-[var(--heading)]">
              <DieMark className="h-4 w-4 text-[#867070] dark:text-[#D5B4B4]" /> Native C++ MatMul Bench
            </h2>
            <Button variant="navy" onClick={runNativeCpp} disabled={busy === 'native'}>
              <Play className="h-3.5 w-3.5" /> {busy === 'native' ? 'Running...' : 'Run 256×256'}
            </Button>
          </div>
          <p className="mb-4 text-xs text-[var(--text-muted)]">
            Compares naive ijk, cache-friendly ikj, tiled blocked, OpenMP, and CBLAS SGEMM compiled with <code className="font-mono">-O3 -march=native</code>.
          </p>
          {nativeRes && (
            <table className="w-full text-left text-xs">
              <thead>
                <tr className="border-b border-[var(--border)] text-[11px] uppercase tracking-wider text-[var(--text-muted)]">
                  <th className="py-2 pr-2 font-semibold">Kernel</th>
                  <th className="py-2 pr-2 font-semibold">Median (ms)</th>
                  <th className="py-2 pr-2 font-semibold">GFLOPS</th>
                  <th className="py-2 font-semibold">Max Err</th>
                </tr>
              </thead>
              <tbody>
                {((nativeRes.results as Array<Record<string, unknown>>) || []).map((r) => (
                  <tr key={String(r.impl)} className="border-b border-[var(--border)]/60 last:border-0">
                    <td className="py-2.5 pr-2 font-mono">{String(r.impl)}</td>
                    <td className="py-2.5 pr-2 font-mono font-semibold text-[var(--heading)]">{Number(r.median_ms).toFixed(4)}</td>
                    <td className="py-2.5 pr-2 font-mono text-[#867070] dark:text-[#D5B4B4]">{Number(r.effective_gflops).toFixed(2)}</td>
                    <td className="py-2.5 font-mono">{Number(r.max_abs_err).toExponential(1)}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          )}
        </Card>
      </div>

      {/* Exports Table */}
      <Card className="mb-6">
        <h2 className="mb-4 text-base font-semibold text-[var(--heading)]">Experiments & Reproducible Exports</h2>
        <div className="overflow-x-auto">
          <table className="w-full text-left text-xs">
            <thead>
              <tr className="border-b border-[var(--border)] text-[11px] uppercase tracking-wider text-[var(--text-muted)]">
                <th className="py-2.5 pr-3 font-semibold">ID</th>
                <th className="py-2.5 pr-3 font-semibold">Name</th>
                <th className="py-2.5 pr-3 font-semibold">Config Hash</th>
                <th className="py-2.5 pr-3 font-semibold">Status</th>
                <th className="py-2.5 font-semibold">Export</th>
              </tr>
            </thead>
            <tbody>
              {experiments.length === 0 && (
                <tr>
                  <td colSpan={5} className="py-8 text-center text-[var(--text-muted)]">
                    No experiments saved yet.
                  </td>
                </tr>
              )}
              {experiments.map((e) => (
                <tr key={e.id} className="border-b border-[var(--border)]/60 last:border-0 hover:bg-[var(--surface-subtle)]">
                  <td className="py-3 pr-3 font-mono text-[var(--text-muted)]">#{e.id}</td>
                  <td className="py-3 pr-3 font-semibold text-[var(--heading)]">{e.name}</td>
                  <td className="py-3 pr-3 font-mono text-[var(--text-muted)]">
                    {((e as unknown as Record<string, unknown>).config_hash as string) || '—'}
                  </td>
                  <td className="py-3 pr-3"><Badge tone={e.status === 'completed' ? 'navy' : 'neutral'}>{e.status}</Badge></td>
                  <td className="py-3">
                    <div className="flex flex-wrap gap-1.5">
                      {(['csv', 'json', 'yaml', 'md'] as const).map((fmt) => (
                        <a
                          key={fmt}
                          href={api.exportUrl(e.id, fmt)}
                          className="inline-flex items-center gap-1 rounded-full border border-[#E4D0D0] bg-[#F5EBEB] dark:bg-[#2D2323] dark:border-[#E4D0D0]/20 px-2.5 py-1 text-[11px] font-medium transition hover:bg-[#867070] hover:text-white hover:border-[#867070]"
                        >
                          <Download className="h-3 w-3" /> {fmt.toUpperCase()}
                        </a>
                      ))}
                    </div>
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </Card>

      {/* Notes & Hypotheses */}
      <div className="grid grid-cols-1 gap-6 lg:grid-cols-2">
        <Card>
          <h2 className="mb-4 flex items-center gap-2 text-base font-semibold text-[var(--heading)]">
            <Plus className="h-4 w-4 text-[#867070] dark:text-[#D5B4B4]" /> Log Research Note
          </h2>
          <div className="space-y-3">
            <input className="tf-input w-full" placeholder="Title (e.g., 512 outperforms 497 at B=8)" value={title} onChange={(e) => setTitle(e.target.value)} />
            <div className="grid grid-cols-1 gap-2 sm:grid-cols-2">
              <select className="tf-input" value={noteExpId} onChange={(e) => setNoteExpId(e.target.value)}>
                <option value="">Link experiment (optional)</option>
                {experiments.map((e) => <option key={e.id} value={e.id}>#{e.id} {e.name}</option>)}
              </select>
              <input className="tf-input" placeholder="Hypothesis tag" value={hypothesis} onChange={(e) => setHypothesis(e.target.value)} />
            </div>
            <textarea rows={4} className="tf-input w-full" placeholder="Observations, potential explanations, and caveats..." value={content} onChange={(e) => setContent(e.target.value)} />
            <Button onClick={handleSaveNote}>Save Note</Button>
          </div>
        </Card>

        <Card>
          <h2 className="mb-4 flex items-center gap-2 text-base font-semibold text-[var(--heading)]">
            <NotebookMark className="h-4 w-4 text-[#867070] dark:text-[#D5B4B4]" /> Saved Notes ({notes.length})
          </h2>
          <div className="max-h-[320px] space-y-3 overflow-y-auto pr-1">
            {notes.length === 0 && <p className="text-xs text-[var(--text-muted)]">No research notes yet.</p>}
            {notes.map((n) => (
              <div key={String(n.id)} className="rounded-2xl border border-[var(--border)] bg-[var(--surface-subtle)] p-4">
                <div className="flex items-center justify-between gap-2">
                  <span className="text-sm font-semibold text-[var(--heading)]">{String(n.title)}</span>
                  {n.experiment_id != null && <Badge tone="purple">Exp #{String(n.experiment_id)}</Badge>}
                </div>
                {Boolean(n.hypothesis) && <div className="mt-1 text-xs font-medium text-[#867070] dark:text-[#D5B4B4]">H: {String(n.hypothesis)}</div>}
                <p className="mt-1.5 text-xs text-[var(--text-muted)] whitespace-pre-wrap leading-relaxed">{String(n.content)}</p>
              </div>
            ))}
          </div>
        </Card>
      </div>
    </div>
  )
}
