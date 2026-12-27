import { useEffect, useState } from 'react'
import { Cpu, HardDrive, RefreshCw, Server } from 'lucide-react'
import { api } from '../services/api'
import type { EnvironmentSnapshot } from '../types'
import { Badge, Button, Card, ErrorBanner, PageHeader, formatBytes } from '../components/ui'

export function SystemInfoPage() {
  const [snap, setSnap] = useState<EnvironmentSnapshot | null>(null)
  const [error, setError] = useState<string | null>(null)

  const refresh = () => {
    setError(null)
    api.getHardware().then(setSnap).catch((e) => setError(e.message))
  }

  useEffect(() => {
    refresh()
  }, [])

  return (
    <div>
      <PageHeader
        title="System Information"
        subtitle="Live hardware and software environment snapshot recorded with every experiment."
        actions={
          <Button variant="secondary" onClick={refresh}>
            <RefreshCw className="h-4 w-4" /> Refresh
          </Button>
        }
      />

      {error && <ErrorBanner message={error} />}

      {snap && (
        <div className="grid grid-cols-1 gap-5 lg:grid-cols-2">
          <Card>
            <h2 className="mb-3 flex items-center gap-2 text-sm font-semibold">
              <Cpu className="h-4 w-4 text-[var(--lavender-ink)]" /> CPU & Memory
            </h2>
            <dl className="space-y-2 text-xs">
              {[
                ['Processor', snap.cpu.model_name || 'Unavailable'],
                ['Architecture', snap.cpu.architecture],
                ['Physical / Logical Cores', `${snap.cpu.physical_cores ?? 'N/A'} / ${snap.cpu.logical_cores ?? 'N/A'}`],
                ['RAM (Available / Total)', `${formatBytes(snap.cpu.available_ram_bytes)} / ${formatBytes(snap.cpu.total_ram_bytes)}`],
                ['PyTorch Threads', `${snap.cpu.pytorch_num_threads ?? 'N/A'} (interop ${snap.cpu.pytorch_interop_threads ?? 'N/A'})`],
                ['BLAS Backend', snap.cpu.blas_backend || 'Unavailable'],
                ['Max Frequency', snap.cpu.max_freq_mhz ? `${snap.cpu.max_freq_mhz} MHz` : 'Unavailable'],
              ].map(([k, v]) => (
                <div key={k} className="flex justify-between gap-4 border-b border-[var(--border)]/60 pb-2 last:border-0">
                  <dt className="text-[var(--text-muted)]">{k}</dt>
                  <dd className="font-mono text-right">{v}</dd>
                </div>
              ))}
            </dl>
            <div className="mt-4">
              <div className="mb-1.5 text-[11px] font-medium uppercase text-[var(--text-muted)]">Cache Hierarchy</div>
              <div className="flex flex-wrap gap-2">
                {Object.entries(snap.cpu.cache_sizes).map(([k, v]) => (
                  <Badge key={k} tone="blue" className="font-mono">{k}: {v}</Badge>
                ))}
              </div>
            </div>
            <div className="mt-4">
              <div className="mb-1.5 text-[11px] font-medium uppercase text-[var(--text-muted)]">Detected SIMD / ISA Flags</div>
              <div className="flex flex-wrap gap-1.5">
                {snap.cpu.instruction_sets.map((f) => (
                  <Badge key={f} tone="lavender" className="font-mono">{f}</Badge>
                ))}
              </div>
            </div>
          </Card>

          <Card>
            <h2 className="mb-3 flex items-center gap-2 text-sm font-semibold">
              <HardDrive className="h-4 w-4 text-[var(--mint-ink)]" /> GPU Devices
            </h2>
            {snap.gpus.length === 0 ? (
              <p className="text-xs text-[var(--text-muted)]">No GPU detected. TensorFit runs smoothly in CPU-only mode.</p>
            ) : (
              <div className="space-y-4">
                {snap.gpus.map((g) => (
                  <div key={g.index} className="rounded-xl border border-[var(--border)] bg-[var(--surface-subtle)]/40 p-4">
                    <div className="mb-2 flex items-center justify-between gap-2">
                      <span className="font-mono text-sm font-semibold">{g.name}</span>
                      <Badge tone={g.cuda_available_in_torch ? 'mint' : 'peach'}>
                        {g.cuda_available_in_torch ? 'PyTorch CUDA' : 'Driver only'}
                      </Badge>
                    </div>
                    <dl className="space-y-1.5 text-xs">
                      <div className="flex justify-between"><dt className="text-[var(--text-muted)]">Memory</dt><dd className="font-mono">{formatBytes(g.free_memory_bytes)} / {formatBytes(g.total_memory_bytes)}</dd></div>
                      <div className="flex justify-between"><dt className="text-[var(--text-muted)]">Compute Capability / SMs</dt><dd className="font-mono">{g.compute_capability || 'N/A'} / {g.multiprocessor_count ?? 'N/A'}</dd></div>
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
            <h2 className="mb-3 flex items-center gap-2 text-sm font-semibold">
              <Server className="h-4 w-4 text-[var(--blue-ink)]" /> Software Stack & Reproducibility Fingerprint
            </h2>
            <div className="grid grid-cols-2 gap-3 text-xs sm:grid-cols-4">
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
                <div key={k} className="rounded-xl border border-[var(--border)] bg-[var(--surface-subtle)]/40 p-3">
                  <div className="text-[11px] text-[var(--text-muted)]">{k}</div>
                  <div className="mt-0.5 truncate font-mono font-medium">{v}</div>
                </div>
              ))}
            </div>
            <div className="mt-4 flex flex-wrap gap-1.5">
              {snap.software.execution_backends.map((b) => (
                <Badge key={b} tone="mint" className="font-mono">{b}</Badge>
              ))}
              {snap.software.onnxruntime_providers.map((p) => (
                <Badge key={p} tone="blue" className="font-mono">{p}</Badge>
              ))}
            </div>
          </Card>
        </div>
      )}
    </div>
  )
}
