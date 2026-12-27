import React from 'react'
import { clsx, type ClassValue } from 'clsx'
import { twMerge } from 'tailwind-merge'

export function cn(...inputs: ClassValue[]) {
  return twMerge(clsx(inputs))
}

export function Card({
  className,
  interactive = false,
  children,
}: {
  className?: string
  interactive?: boolean
  children: React.ReactNode
}) {
  return (
    <div className={cn('tf-card p-6', interactive && 'tf-card-interactive', className)}>
      {children}
    </div>
  )
}

export type BadgeTone = 'navy' | 'purple' | 'plum' | 'rose' | 'neutral' | 'mint' | 'blue' | 'peach' | 'lavender'

const TONE_MAP: Record<BadgeTone, string> = {
  // High-contrast solid WCAG AA white-text brand pills
  navy: 'bg-[#1D356D] text-white border-[#1D356D]',
  purple: 'bg-[#52366F] text-white border-[#52366F]',
  plum: 'bg-[#86396E] text-white border-[#86396E]',
  rose: 'bg-[#C23E73] text-white border-[#C23E73]',
  // Semantic aliases mapped harmoniously to the 4-color brand palette
  lavender: 'bg-[#52366F] text-white border-[#52366F]',
  blue: 'bg-[#1D356D] text-white border-[#1D356D]',
  mint: 'bg-[#1D356D]/10 text-[#1D356D] dark:bg-[#1D356D] dark:text-white border-[#1D356D]/20 dark:border-white/15',
  peach: 'bg-[#86396E]/12 text-[#86396E] dark:bg-[#86396E] dark:text-white border-[#86396E]/25 dark:border-white/15',
  neutral: 'bg-[var(--surface-subtle)] text-[var(--text-muted)] border-[var(--border-strong)]',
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
        'inline-flex items-center gap-1 rounded-full border px-2.5 py-0.5 text-[11px] font-semibold tracking-wide whitespace-nowrap',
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
  variant?: 'primary' | 'secondary' | 'navy' | 'ghost' | 'danger'
}) {
  const styles = {
    primary: 'tf-btn-primary rounded-full disabled:opacity-50 disabled:shadow-none',
    secondary:
      'bg-[#52366F] hover:bg-[#86396E] text-white rounded-full shadow-sm active:scale-[0.97] transition-all duration-200 disabled:opacity-50',
    navy:
      'bg-[#1D356D] hover:bg-[#52366F] text-white rounded-full shadow-sm active:scale-[0.97] transition-all duration-200 disabled:opacity-50',
    ghost:
      'rounded-full bg-[var(--surface-subtle)] hover:bg-[#86396E]/12 text-[var(--text)] border border-[var(--border)] active:scale-[0.97] transition-all duration-200 disabled:opacity-50',
    danger:
      'rounded-full bg-[#C23E73] hover:bg-[#86396E] text-white shadow-sm active:scale-[0.97] transition-all duration-200 disabled:opacity-50',
  }
  return (
    <button
      className={cn(
        'inline-flex items-center justify-center gap-2 px-5 py-2.5 text-sm font-medium cursor-pointer disabled:cursor-not-allowed select-none',
        styles[variant],
        className,
      )}
      {...props}
    />
  )
}

export function SegmentedControl<T extends string>({
  options,
  value,
  onChange,
  className,
}: {
  options: Array<{ value: T; label: string }>
  value: T
  onChange: (v: T) => void
  className?: string
}) {
  return (
    <div
      role="tablist"
      className={cn(
        'inline-flex flex-wrap items-center gap-1 rounded-full border border-[var(--border)] bg-[var(--surface-subtle)] p-1 backdrop-blur-md',
        className,
      )}
    >
      {options.map((opt) => {
        const active = opt.value === value
        return (
          <button
            key={opt.value}
            role="tab"
            aria-selected={active}
            onClick={() => onChange(opt.value)}
            className={cn(
              'rounded-full px-3.5 py-1.5 text-xs font-medium transition-all duration-200 cursor-pointer active:scale-[0.97]',
              active
                ? 'bg-[#52366F] text-white shadow-sm'
                : 'text-[var(--text-muted)] hover:text-[var(--heading)]',
            )}
          >
            {opt.label}
          </button>
        )
      })}
    </div>
  )
}

export function StatCard({
  label,
  value,
  sub,
  tone = 'navy',
  icon,
}: {
  label: string
  value: string
  sub?: string
  tone?: BadgeTone
  icon?: React.ReactNode
}) {
  const iconBg: Record<BadgeTone, string> = {
    navy: 'bg-[#1D356D] text-white',
    purple: 'bg-[#52366F] text-white',
    plum: 'bg-[#86396E] text-white',
    rose: 'bg-[#C23E73] text-white',
    blue: 'bg-[#1D356D] text-white',
    lavender: 'bg-[#52366F] text-white',
    mint: 'bg-[#1D356D] text-white',
    peach: 'bg-[#86396E] text-white',
    neutral: 'bg-[#52366F] text-white',
  }
  const barColor: Record<BadgeTone, string> = {
    navy: 'from-[#1D356D] to-[#52366F]',
    purple: 'from-[#52366F] to-[#86396E]',
    plum: 'from-[#86396E] to-[#C23E73]',
    rose: 'from-[#C23E73] to-[#86396E]',
    blue: 'from-[#1D356D] to-[#52366F]',
    lavender: 'from-[#52366F] to-[#86396E]',
    mint: 'from-[#1D356D] to-[#86396E]',
    peach: 'from-[#86396E] to-[#C23E73]',
    neutral: 'from-[#1D356D] to-[#52366F]',
  }
  return (
    <Card interactive className="relative overflow-hidden flex flex-col justify-between gap-4 p-5 sm:p-6">
      <div className={cn('absolute inset-x-0 top-0 h-[3px] bg-gradient-to-r opacity-90', barColor[tone])} />
      <div className="flex items-start justify-between gap-3">
        <span className="text-[11px] font-semibold uppercase tracking-[0.06em] text-[var(--text-muted)]">
          {label}
        </span>
        {icon && (
          <div className={cn('flex h-9 w-9 shrink-0 items-center justify-center rounded-xl shadow-sm', iconBg[tone])}>
            {icon}
          </div>
        )}
      </div>
      <div>
        <div className="font-mono text-3xl font-semibold tracking-tight text-[var(--heading)]">
          {value}
        </div>
        {sub && <div className="mt-1.5 text-xs text-[var(--text-muted)] leading-snug">{sub}</div>}
      </div>
    </Card>
  )
}

export function SkeletonCard({ className }: { className?: string }) {
  return (
    <Card className={cn('space-y-3', className)}>
      <div className="tf-skeleton h-3 w-24" />
      <div className="tf-skeleton h-8 w-28" />
      <div className="tf-skeleton h-3 w-40" />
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
    <div className="relative overflow-hidden flex flex-col items-center justify-center rounded-3xl border border-dashed border-[var(--border-strong)] bg-[var(--surface)]/70 px-6 py-14 text-center backdrop-blur-xl">
      <div
        className="pointer-events-none absolute inset-0 opacity-[0.07]"
        style={{ background: 'radial-gradient(circle at 50% 0%, #C23E73, #52366F 55%, transparent 75%)' }}
      />
      {icon && (
        <div className="relative mb-4 flex h-12 w-12 items-center justify-center rounded-2xl bg-gradient-to-br from-[#52366F] to-[#86396E] text-white shadow-md">
          {icon}
        </div>
      )}
      <h3 className="relative text-base font-semibold text-[var(--heading)]">{title}</h3>
      <p className="relative mt-1.5 max-w-md text-sm text-[var(--text-muted)] leading-relaxed">{description}</p>
      {action && <div className="relative mt-5">{action}</div>}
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
    <div className="mb-8 flex flex-wrap items-end justify-between gap-4">
      <div className="max-w-3xl">
        <div className="flex flex-wrap items-center gap-3">
          <h1 className="text-3xl font-semibold tracking-[-0.03em] text-[var(--heading)] sm:text-[2.1rem]">
            {title}
          </h1>
          {badge}
        </div>
        <p className="mt-2 text-sm text-[var(--text-muted)] leading-relaxed sm:text-[0.95rem]">
          {subtitle}
        </p>
      </div>
      {actions && <div className="flex flex-wrap items-center gap-2.5">{actions}</div>}
    </div>
  )
}

export function ErrorBanner({ message }: { message: string }) {
  return (
    <div
      role="alert"
      className="mb-5 flex items-center gap-3 rounded-2xl border border-[#C23E73]/30 bg-[#C23E73]/10 dark:bg-[#C23E73]/20 px-4 py-3.5 text-sm font-medium text-[#86396E] dark:text-white backdrop-blur-md"
    >
      <span className="h-2 w-2 shrink-0 rounded-full bg-[#C23E73]" />
      <span>{message}</span>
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
