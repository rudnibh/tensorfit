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

export type BadgeTone = 'navy' | 'purple' | 'plum' | 'rose' | 'neutral' | 'mint' | 'blue' | 'peach' | 'lavender' | 'taupe' | 'blush' | 'petal' | 'porcelain'

// Harmonized directly to #867070, #D5B4B4, #E4D0D0, #F5EBEB with AA contrast
const TONE_MAP: Record<BadgeTone, string> = {
  taupe: 'bg-[#867070] text-white border-[#867070]',
  blush: 'bg-[#D5B4B4] text-[#3E3131] border-[#D5B4B4]',
  petal: 'bg-[#E4D0D0] text-[#463636] border-[#D5B4B4]/70',
  porcelain: 'bg-[#F5EBEB] text-[#5C4949] border-[#E4D0D0] dark:bg-[#2D2323] dark:text-[#F5EBEB] dark:border-[#E4D0D0]/20',
  // Legacy tone names remapped seamlessly
  navy: 'bg-[#867070] text-white border-[#867070]',
  purple: 'bg-[#D5B4B4] text-[#3E3131] border-[#D5B4B4]',
  plum: 'bg-[#E4D0D0] text-[#463636] border-[#D5B4B4]/70',
  rose: 'bg-[#6F5B5B] text-white border-[#6F5B5B]',
  lavender: 'bg-[#E4D0D0] text-[#463636] border-[#D5B4B4]/70',
  blue: 'bg-[#D5B4B4] text-[#3E3131] border-[#D5B4B4]',
  mint: 'bg-[#867070] text-white border-[#867070]',
  peach: 'bg-[#F5EBEB] text-[#5C4949] border-[#E4D0D0] dark:bg-[#2D2323] dark:text-[#F5EBEB] dark:border-[#E4D0D0]/20',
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
      'bg-[#D5B4B4] hover:bg-[#C8A1A1] text-[#3E3131] rounded-full shadow-sm active:scale-[0.97] transition-all duration-200 disabled:opacity-50',
    navy:
      'bg-[#867070] hover:bg-[#6F5B5B] text-white rounded-full shadow-sm active:scale-[0.97] transition-all duration-200 disabled:opacity-50',
    ghost:
      'rounded-full bg-[#F5EBEB] dark:bg-[#2D2323] hover:bg-[#E4D0D0] dark:hover:bg-[#3A2E2E] text-[#463636] dark:text-[#F5EBEB] border border-[#E4D0D0] dark:border-[#E4D0D0]/20 active:scale-[0.97] transition-all duration-200 disabled:opacity-50',
    danger:
      'rounded-full bg-[#6F5B5B] hover:bg-[#594848] text-white shadow-sm active:scale-[0.97] transition-all duration-200 disabled:opacity-50',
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
        'inline-flex flex-wrap items-center gap-1 rounded-full border border-[var(--border)] bg-[#F5EBEB] dark:bg-[#2D2323] p-1 backdrop-blur-md',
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
                ? 'bg-[#867070] text-white shadow-sm'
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
  tone = 'taupe',
  icon,
}: {
  label: string
  value: string
  sub?: string
  tone?: BadgeTone
  icon?: React.ReactNode
}) {
  const iconBg: Record<BadgeTone, string> = {
    taupe: 'bg-[#867070] text-white',
    blush: 'bg-[#D5B4B4] text-[#3E3131]',
    petal: 'bg-[#E4D0D0] text-[#3E3131]',
    porcelain: 'bg-[#F5EBEB] text-[#5C4949]',
    navy: 'bg-[#867070] text-white',
    purple: 'bg-[#D5B4B4] text-[#3E3131]',
    plum: 'bg-[#E4D0D0] text-[#3E3131]',
    rose: 'bg-[#6F5B5B] text-white',
    blue: 'bg-[#D5B4B4] text-[#3E3131]',
    lavender: 'bg-[#E4D0D0] text-[#3E3131]',
    mint: 'bg-[#867070] text-white',
    peach: 'bg-[#D5B4B4] text-[#3E3131]',
    neutral: 'bg-[#E4D0D0] text-[#3E3131]',
  }
  const barColor: Record<BadgeTone, string> = {
    taupe: 'from-[#867070] to-[#D5B4B4]',
    blush: 'from-[#D5B4B4] to-[#E4D0D0]',
    petal: 'from-[#E4D0D0] to-[#F5EBEB]',
    porcelain: 'from-[#E4D0D0] to-[#D5B4B4]',
    navy: 'from-[#867070] to-[#D5B4B4]',
    purple: 'from-[#D5B4B4] to-[#867070]',
    plum: 'from-[#E4D0D0] to-[#D5B4B4]',
    rose: 'from-[#6F5B5B] to-[#D5B4B4]',
    blue: 'from-[#867070] to-[#E4D0D0]',
    lavender: 'from-[#D5B4B4] to-[#E4D0D0]',
    mint: 'from-[#867070] to-[#D5B4B4]',
    peach: 'from-[#D5B4B4] to-[#F5EBEB]',
    neutral: 'from-[#D5B4B4] to-[#E4D0D0]',
  }
  return (
    <Card interactive className="relative overflow-hidden flex flex-col justify-between gap-4 p-5 sm:p-6">
      <div className={cn('absolute inset-x-0 top-0 h-[3px] bg-gradient-to-r', barColor[tone])} />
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
    <div className="relative overflow-hidden flex flex-col items-center justify-center rounded-3xl border border-dashed border-[#D5B4B4] bg-[#F5EBEB]/65 dark:bg-[#221B1B]/75 px-6 py-14 text-center backdrop-blur-xl">
      {icon && (
        <div className="relative mb-4 flex h-12 w-12 items-center justify-center rounded-2xl bg-[#867070] text-white shadow-md">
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
      className="mb-5 flex items-center gap-3 rounded-2xl border border-[#D5B4B4] bg-[#F5EBEB] dark:bg-[#3A2828] px-4 py-3.5 text-sm font-medium text-[#5C4949] dark:text-[#F5EBEB] backdrop-blur-md"
    >
      <span className="h-2 w-2 shrink-0 rounded-full bg-[#867070]" />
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
