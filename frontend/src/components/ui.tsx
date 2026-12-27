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
    <div className={cn('tf-card p-5 sm:p-6', interactive && 'tf-card-interactive', className)}>
      {children}
    </div>
  )
}

export type BadgeTone =
  | 'navy'
  | 'purple'
  | 'plum'
  | 'rose'
  | 'neutral'
  | 'mint'
  | 'blue'
  | 'peach'
  | 'lavender'
  | 'taupe'
  | 'blush'
  | 'petal'
  | 'porcelain'

const TONE_MAP: Record<BadgeTone, string> = {
  taupe: 'bg-[#867070] text-white border-[#867070]',
  blush: 'bg-[#D5B4B4] text-[#3A2E2E] border-[#D5B4B4]',
  petal: 'bg-[#E4D0D0] text-[#4E3E3E] border-[#D5B4B4]/70',
  porcelain: 'bg-[#F5EBEB] text-[#5C4949] border-[#E4D0D0] dark:bg-[#282020] dark:text-[#F5EBEB] dark:border-[#E4D0D0]/20',
  navy: 'bg-[#867070] text-white border-[#867070]',
  purple: 'bg-[#D5B4B4] text-[#3A2E2E] border-[#D5B4B4]',
  plum: 'bg-[#E4D0D0] text-[#4E3E3E] border-[#D5B4B4]/70',
  rose: 'bg-[#685555] text-white border-[#685555]',
  lavender: 'bg-[#E4D0D0] text-[#4E3E3E] border-[#D5B4B4]/70',
  blue: 'bg-[#D5B4B4] text-[#3A2E2E] border-[#D5B4B4]',
  mint: 'bg-[#867070] text-white border-[#867070]',
  peach: 'bg-[#F5EBEB] text-[#5C4949] border-[#E4D0D0] dark:bg-[#282020] dark:text-[#F5EBEB] dark:border-[#E4D0D0]/20',
  neutral: 'bg-transparent text-[var(--text-muted)] border-[var(--border-strong)]',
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
        'inline-flex items-center gap-1 rounded-md border px-2 py-0.5 text-[11px] font-medium whitespace-nowrap',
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
    primary: 'tf-btn-primary rounded-lg disabled:opacity-50',
    secondary:
      'bg-[#F5EBEB] dark:bg-[#282020] hover:bg-[#E4D0D0] dark:hover:bg-[#352A2A] text-[#3A2E2E] dark:text-[#F5EBEB] border border-[#D5B4B4]/80 dark:border-[#E4D0D0]/20 rounded-lg active:scale-[0.98] transition-all disabled:opacity-50',
    navy:
      'bg-[#867070] hover:bg-[#685555] text-white rounded-lg active:scale-[0.98] transition-all disabled:opacity-50',
    ghost:
      'rounded-lg hover:bg-[#F5EBEB] dark:hover:bg-[#282020] text-[var(--text-muted)] hover:text-[var(--heading)] transition-all disabled:opacity-50',
    danger:
      'rounded-lg bg-[#685555] hover:bg-[#524242] text-white active:scale-[0.98] transition-all disabled:opacity-50',
  }
  return (
    <button
      className={cn(
        'inline-flex items-center justify-center gap-2 px-4 py-2 text-[13px] font-medium cursor-pointer disabled:cursor-not-allowed select-none',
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
        'inline-flex flex-wrap items-center gap-0.5 rounded-lg border border-[var(--border)] bg-[#F5EBEB] dark:bg-[#282020] p-0.5',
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
              'rounded-md px-3 py-1 text-xs font-medium transition-colors cursor-pointer',
              active
                ? 'bg-[#FFFFFF] dark:bg-[#867070] text-[#4E3E3E] dark:text-white border border-[#E4D0D0] dark:border-[#867070]'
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
  tone: _tone,
  icon: _icon,
}: {
  label: string
  value: string
  sub?: string
  tone?: BadgeTone
  icon?: React.ReactNode
}) {
  return (
    <div className="tf-card p-5 flex flex-col justify-between gap-2.5">
      <div className="text-[11px] font-medium uppercase tracking-[0.06em] text-[var(--text-muted)]">
        {label}
      </div>
      <div className="font-mono text-2xl sm:text-[1.75rem] font-medium tracking-tight text-[var(--heading)] tabular-nums">
        {value}
      </div>
      {sub && <div className="text-xs text-[var(--text-muted)] leading-snug">{sub}</div>}
    </div>
  )
}

export function SkeletonCard({ className }: { className?: string }) {
  return (
    <div className={cn('tf-card p-5 space-y-3', className)}>
      <div className="tf-skeleton h-3 w-24" />
      <div className="tf-skeleton h-7 w-20" />
      <div className="tf-skeleton h-3 w-36" />
    </div>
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
    <div className="flex flex-col items-center justify-center rounded-xl border border-dashed border-[#D5B4B4] bg-[#F5EBEB]/45 dark:bg-[#1F1919] px-6 py-12 text-center">
      {icon && <div className="mb-3 text-[#867070] dark:text-[#D5B4B4]">{icon}</div>}
      <h3 className="font-serif-display text-lg text-[var(--heading)]">{title}</h3>
      <p className="mt-1 max-w-md text-xs text-[var(--text-muted)] leading-relaxed">{description}</p>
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
    <div className="mb-7 pb-5 border-b border-[var(--border)] flex flex-wrap items-end justify-between gap-4">
      <div className="max-w-3xl">
        <div className="flex flex-wrap items-center gap-3">
          <h1 className="font-serif-display text-3xl sm:text-[2.25rem] font-normal text-[var(--heading)] leading-tight">
            {title}
          </h1>
          {badge}
        </div>
        <p className="mt-1.5 text-sm text-[var(--text-muted)] leading-relaxed">{subtitle}</p>
      </div>
      {actions && <div className="flex flex-wrap items-center gap-2">{actions}</div>}
    </div>
  )
}

export function ErrorBanner({ message }: { message: string }) {
  return (
    <div
      role="alert"
      className="mb-5 flex items-center gap-2.5 rounded-lg border border-[#D5B4B4] bg-[#F5EBEB] dark:bg-[#332424] px-4 py-3 text-xs font-medium text-[#4E3E3E] dark:text-[#F5EBEB]"
    >
      <span className="h-1.5 w-1.5 shrink-0 rounded-full bg-[#867070]" />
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
