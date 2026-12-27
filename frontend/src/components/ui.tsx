import React from 'react'
import { clsx, type ClassValue } from 'clsx'
import { twMerge } from 'tailwind-merge'

export function cn(...inputs: ClassValue[]) {
  return twMerge(clsx(inputs))
}

export function Card({ className, children }: { className?: string; children: React.ReactNode }) {
  return <div className={cn('tf-card p-5', className)}>{children}</div>
}

export type BadgeTone = 'lavender' | 'blue' | 'mint' | 'peach' | 'rose' | 'neutral'

const TONE_MAP: Record<BadgeTone, string> = {
  lavender: 'bg-[var(--lavender-soft)] text-[var(--lavender-ink)] border-[var(--lavender)]/30',
  blue: 'bg-[var(--blue-soft)] text-[var(--blue-ink)] border-[var(--blue)]/40',
  mint: 'bg-[var(--mint-soft)] text-[var(--mint-ink)] border-[var(--mint)]/60',
  peach: 'bg-[var(--peach-soft)] text-[var(--peach-ink)] border-[var(--peach)]/60',
  rose: 'bg-[var(--rose-soft)] text-[var(--rose-ink)] border-[var(--rose)]/60',
  neutral: 'bg-[var(--surface-subtle)] text-[var(--text-muted)] border-[var(--border)]',
}

export function Badge({
  tone = 'neutral',
  className,
  children,
}: {
  tone?: BadgeTone
  className?: string
  children: React.ReactNode
}) {
  return (
    <span
      className={cn(
        'inline-flex items-center gap-1 rounded-full border px-2.5 py-0.5 text-xs font-medium',
        TONE_MAP[tone],
        className,
      )}
    >
      {children}
    </span>
  )
}

export function Button({
  variant = 'primary',
  className,
  ...props
}: React.ButtonHTMLAttributes<HTMLButtonElement> & {
  variant?: 'primary' | 'secondary' | 'ghost' | 'danger'
}) {
  const styles = {
    primary: 'bg-[#6D4AFF] hover:bg-[#5B3CE6] text-white shadow-sm disabled:opacity-50',
    secondary: 'bg-[var(--surface)] hover:bg-[var(--surface-subtle)] text-[var(--text)] border border-[var(--border)] disabled:opacity-50',
    ghost: 'hover:bg-[var(--surface-subtle)] text-[var(--text-muted)] hover:text-[var(--text)] disabled:opacity-50',
    danger: 'bg-[#E11D48] hover:bg-[#BE123C] text-white disabled:opacity-50',
  }
  return (
    <button
      className={cn(
        'inline-flex items-center justify-center gap-2 rounded-xl px-4 py-2 text-sm font-medium transition-all cursor-pointer disabled:cursor-not-allowed',
        styles[variant],
        className,
      )}
      {...props}
    />
  )
}

export function StatCard({
  label,
  value,
  sub,
  tone = 'lavender',
  icon,
}: {
  label: string
  value: string
  sub?: string
  tone?: BadgeTone
  icon?: React.ReactNode
}) {
  const accent: Record<BadgeTone, string> = {
    lavender: 'bg-[var(--lavender-soft)] text-[var(--lavender-ink)]',
    blue: 'bg-[var(--blue-soft)] text-[var(--blue-ink)]',
    mint: 'bg-[var(--mint-soft)] text-[var(--mint-ink)]',
    peach: 'bg-[var(--peach-soft)] text-[var(--peach-ink)]',
    rose: 'bg-[var(--rose-soft)] text-[var(--rose-ink)]',
    neutral: 'bg-[var(--surface-subtle)] text-[var(--text-muted)]',
  }
  return (
    <Card className="flex flex-col justify-between gap-3">
      <div className="flex items-start justify-between gap-2">
        <span className="text-xs font-medium uppercase tracking-wider text-[var(--text-muted)]">{label}</span>
        {icon && <div className={cn('rounded-xl p-2', accent[tone])}>{icon}</div>}
      </div>
      <div>
        <div className="font-mono text-2xl font-semibold tracking-tight text-[var(--text)]">{value}</div>
        {sub && <div className="mt-1 text-xs text-[var(--text-muted)]">{sub}</div>}
      </div>
    </Card>
  )
}

export function EmptyState({
  title,
  description,
  icon,
  action,
}: {
  title: string
  description: string
  icon?: React.ReactNode
  action?: React.ReactNode
}) {
  return (
    <div className="flex flex-col items-center justify-center rounded-2xl border border-dashed border-[var(--border)] bg-[var(--surface-subtle)]/50 px-6 py-12 text-center">
      {icon && <div className="mb-3 rounded-2xl bg-[var(--lavender-soft)] p-3 text-[var(--lavender-ink)]">{icon}</div>}
      <h3 className="text-sm font-semibold text-[var(--text)]">{title}</h3>
      <p className="mt-1 max-w-md text-xs text-[var(--text-muted)]">{description}</p>
      {action && <div className="mt-4">{action}</div>}
    </div>
  )
}

export function PageHeader({
  title,
  subtitle,
  badge,
  actions,
}: {
  title: string
  subtitle: string
  badge?: React.ReactNode
  actions?: React.ReactNode
}) {
  return (
    <div className="mb-6 flex flex-wrap items-end justify-between gap-4">
      <div>
        <div className="flex items-center gap-2.5">
          <h1 className="text-2xl font-semibold tracking-tight text-[var(--text)]">{title}</h1>
          {badge}
        </div>
        <p className="mt-1 text-sm text-[var(--text-muted)]">{subtitle}</p>
      </div>
      {actions && <div className="flex flex-wrap items-center gap-2">{actions}</div>}
    </div>
  )
}

export function ErrorBanner({ message }: { message: string }) {
  return (
    <div className="mb-4 rounded-xl border border-[#F9A8D4] bg-[var(--rose-soft)] px-4 py-3 text-sm text-[var(--rose-ink)]">
      {message}
    </div>
  )
}

export function formatBytes(bytes: number | null | undefined): string {
  if (bytes == null || !Number.isFinite(bytes)) return 'N/A'
  if (bytes < 1024) return `${bytes} B`
  if (bytes < 1024 ** 2) return `${(bytes / 1024).toFixed(1)} KiB`
  if (bytes < 1024 ** 3) return `${(bytes / 1024 ** 2).toFixed(1)} MiB`
  return `${(bytes / 1024 ** 3).toFixed(2)} GiB`
}

export function formatNum(n: number | null | undefined, digits = 3): string {
  if (n == null || !Number.isFinite(n)) return '—'
  if (Math.abs(n) >= 1e9) return `${(n / 1e9).toFixed(2)}B`
  if (Math.abs(n) >= 1e6) return `${(n / 1e6).toFixed(2)}M`
  if (Math.abs(n) >= 1e3) return `${(n / 1e3).toFixed(1)}K`
  return n.toFixed(digits)
}
