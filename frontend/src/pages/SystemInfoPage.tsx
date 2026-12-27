import { useEffect, useState } from 'react'
import { Cpu, HardDrive, RefreshCw, Server } from 'lucide-react'
import { api } from '../services/api'
import type { EnvironmentSnapshot } from '../types'
import { Badge, Button, Card, ErrorBanner, PageHeader, SkeletonCard, formatBytes } from '../components/ui'

export function SystemInfoPage() {
  const [snap, setSnap] = useState<EnvironmentSnapshot | null>(null)
  const [loading, setLoading] = useState(true)
  const [error, setError] = useState<string | null>(null)

  const refresh = () => {
    setError(null)
    setLoading(true)
    api
      .getHardware()
      .then(setSnap)
      .catch((e) => setError(e.message))
      .finally(() => setLoading(false))
  }

  useEffect(() => {
    refresh()
  }, [])

  return (
    <div>
      <PageHeader
        title="System Information"
        subtitle="Live hardware and software environment snapshot persisted alongside every experiment."
        actions={
          <Button variant="secondary" onClick={refresh}>
            <RefreshCw className="h-4 w-4" /> Refresh
          </Button>
        }
      />

      {error && <ErrorBanner message={error} />}

      {loading && !snap && (
        <div className="grid grid-cols-1 gap-5 lg:grid-cols-2">
          <SkeletonCard />
          <SkeletonCard />
        </div>
      )}

      {snap && (
        <div className="grid grid-cols-1 gap-6 lg:grid-cols-2">
          <Card interactive>
            <h2 className="mb-4 flex items-center gap-2.5 text-base font-semibold text-[var(--heading)]">
              <div className="flex h-8 w-8 items-center justify-center rounded-xl bg-[#1D356D] text-white">
                <Cpu className="h-4 w-4" />
              </div>
              CPU & Memory
            </h2>
            <dl className="space-y-2.5 text-xs">
              {[
                ['Processor', snap.cpu.model_name || 'Unavailable'],
                ['Architecture', snap.cpu.architecture],
                ['Physical / Logical Cores', `${snap.cpu.physical_cores ?? 'N/A'} / ${snap.cpu.logical_cores ?? 'N/A'}`],
                ['RAM (Available / Total)', `${formatBytes(snap.cpu.available_ram_bytes)} / ${formatBytes(snap.cpu.total_ram_bytes)}`],
                ['PyTorch Threads', `${snap.cpu.pytorch_num_threads ?? 'N/A'} (interop ${snap.cpu.pytorch_interop_threads ?? 'N/A'})`],
                ['BLAS Backend', snap.cpu.blas_backend || 'Unavailable'],
                ['Max Frequency', snap.cpu.max_freq_mhz ? `${snap.cpu.max_freq_mhz} MHz` : 'Unavailable'],
              ].map(([k, v]) => (
                <div key={k} className="flex justify-between gap-4 border-b border-[var(--border)]/70 pb-2.5 last:border-0">
                  <dt className="text-[var(--text-muted)]">{k}</dt>
                  <dd className="font-mono text-right font-medium text-[var(--heading)]">{v}</dd>
                </div>
              ))}
            </dl>
            <div className="mt-5">
              <div className="mb-2 text-[11px] font-semibold uppercase tracking-wider text-[var(--text-muted)]">Cache Hierarchy</div>
              <div className="flex flex-wrap gap-2">
                {Object.entries(snap.cpu.cache_sizes).map(([k, v]) => (
                  <Badge key={k} tone="navy" className="font-mono">{k}: {v}</Badge>
                ))}
              </div>
            </div>
            <div className="mt-5">
              <div className="mb-2 text-[11px] font-semibold uppercase tracking-wider text-[var(--text-muted)]">Detected SIMD / ISA Flags</div>
              <div className="flex flex-wrap gap-1.5">
                {snap.cpu.instruction_sets.map((f) => (
                  <Badge key={f} tone="purple" className="font-mono">{f}</Badge>
                ))}
              </div>
            </div>
          </Card>

          <Card interactive>
            <h2 className="mb-4 flex items-center gap-2.5 text-base font-semibold text-[var(--heading)]">
              <div className="flex h-8 w-8 items-center justify-center rounded-xl bg-[#86396E] text-white">
                <HardDrive className="h-4 w-4" />
              </div>
              GPU Devices
            </h2>
            {snap.gpus.length === 0 ? (
              <p className="text-xs text-[var(--text-muted)]">No GPU detected. TensorFit runs seamlessly in CPU-only mode.</p>
            ) : (
              <div className="space-y-4">
                {snap.gpus.map((g) => (
                  <div key={g.index} className="rounded-2xl border border-[var(--border)] bg-[var(--surface-subtle)] p-5">
                    <div className="mb-3 flex flex-wrap items-center justify-between gap-2">
                      <span className="font-mono text-sm font-semibold text-[var(--heading)]">{g.name}</span>
                      <Badge tone={g.cuda_available_in_torch ? 'rose' : 'plum'}>
                        {g.cuda_available_in_torch ? 'PyTorch CUDA' : 'Driver only'}
                      </Badge>
                    </div>
                    <dl className="space-y-2 text-xs">
                      <div className="flex justify-between"><dt className="text-[var(--text-muted)]">Memory</dt><dd className="font-mono">{formatBytes(g.free_memory_bytes)} / {formatBytes(g.total_memory_bytes)}</dd></div>
                      <div className="flex justify-between"><dt className="text-[var(--text-muted)]">Compute Cap / SMs</dt><dd className="font-mono">{g.compute_capability || 'N/A'} / {g.multiprocessor_count ?? 'N/A'}</dd></div>
                      <div className="flex justify-between"><dt className="text-[var(--text-muted)]">Driver / CUDA UMD</dt><dd className="font-mono">{g.driver_version || 'N/A'} / {g.cuda_driver_version || 'N/A'}</dd></div>
                      <div className="flex justify-between"><dt className="text-[var(--text-muted)]">Temp / Util / Power</dt><dd className="font-mono">{g.temperature_c != null ? `${g.temperature_c}°C` : 'N/A'} · {g.utilization_pct != null ? `${g.utilization_pct}%` : 'N/A'} · {g.power_draw_w != null ? `${g.power_draw_w}W` : 'N/A'}</dd></div>
                      <div className="flex justify-between"><dt className="text-[var(--text-muted)]">Supported Precisions</dt><dd className="font-mono">{g.supported_precisions.join(', ') || 'Unknown'}</dd></div>
                    </dl>
                  </div>
                ))}
              </div>
            )}
          </Card>

          <Card className="lg:col-span-2">
            <h2 className="mb-4 flex items-center gap-2.5 text-base font-semibold text-[var(--heading)]">
              <div
                className="flex h-8 w-8 items-center justify-center rounded-xl text-white"
                style={{ background: 'linear-gradient(135deg, #1D356D, #52366F, #C23E73)' }}
              >
                <Server className="h-4 w-4" />
              </div>
              Software Stack & Reproducibility Fingerprint
            </h2>
            <div className="grid grid-cols-2 gap-3 text-xs sm:grid-cols-3 lg:grid-cols-4">
              {[
                ['OS', `${snap.software.os_name} ${snap.software.os_release}`],
                ['Python', snap.software.python_version],
                ['PyTorch', snap.software.pytorch_version || 'N/A'],
                ['Torchvision', snap.software.torchvision_version || 'N/A'],
                ['NumPy', snap.software.numpy_version],
                ['Scikit-learn', snap.software.sklearn_version || 'N/A'],
                ['ONNX / ORT', `${snap.software.onnx_version || 'N/A'} / ${snap.software.onnxruntime_version || 'N/A'}`],
                ['CUDA / cuDNN', `${snap.software.cuda_version || 'N/A'} / ${snap.software.cudnn_version || 'N/A'}`],
                ['Triton', snap.software.triton_version || 'N/A'],
                ['Quantized Engines', snap.software.quantized_engines.join(', ') || 'None'],
                ['Git Commit', snap.software.git_commit || 'unavailable'],
                ['Fingerprint', snap.fingerprint],
              ].map(([k, v]) => (
                <div key={k} className="rounded-2xl border border-[var(--border)] bg-[var(--surface-subtle)] p-3.5">
                  <div className="text-[11px] font-medium text-[var(--text-muted)]">{k}</div>
                  <div className="mt-1 truncate font-mono font-semibold text-[var(--heading)]">{v}</div>
                </div>
              ))}
            </div>
            <div className="mt-5 flex flex-wrap gap-2">
              {snap.software.execution_backends.map((b) => (
                <Badge key={b} tone="navy" className="font-mono">{b}</Badge>
              ))}
              {snap.software.onnxruntime_providers.map((p) => (
                <Badge key={p} tone="plum" className="font-mono">{p}</Badge>
              ))}
            </div>
          </Card>
        </div>
      )}
    </div>
  )
}
