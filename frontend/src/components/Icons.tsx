import React from 'react'

type IconProps = { className?: string }

/** Custom minimalist hairline marks drawn specifically for TensorFit (18x18 / 20x20 grid). */

export function LogoMark({ className = 'h-5 w-5' }: IconProps) {
  return (
    <svg viewBox="0 0 24 24" fill="none" className={className} aria-hidden="true">
      <rect x="3" y="3" width="7" height="7" rx="1.2" stroke="currentColor" strokeWidth="1.6" />
      <rect x="14" y="3" width="7" height="7" rx="1.2" stroke="currentColor" strokeWidth="1.6" opacity="0.55" />
      <rect x="3" y="14" width="7" height="7" rx="1.2" stroke="currentColor" strokeWidth="1.6" opacity="0.55" />
      <rect x="14" y="14" width="7" height="7" rx="1.2" fill="currentColor" />
    </svg>
  )
}

export function OverviewMark({ className = 'h-4 w-4' }: IconProps) {
  return (
    <svg viewBox="0 0 20 20" fill="none" className={className} aria-hidden="true">
      <path d="M3 15.5V4.5M3 15.5H17" stroke="currentColor" strokeWidth="1.4" strokeLinecap="round" />
      <path d="M5.5 12L8.5 8.5L11.5 11L15.5 6" stroke="currentColor" strokeWidth="1.4" strokeLinecap="round" strokeLinejoin="round" />
    </svg>
  )
}

export function BenchMark({ className = 'h-4 w-4' }: IconProps) {
  return (
    <svg viewBox="0 0 20 20" fill="none" className={className} aria-hidden="true">
      <circle cx="10" cy="10.5" r="6" stroke="currentColor" strokeWidth="1.4" />
      <path d="M10 10.5L13 7.5M8 3H12M10 3V4.5" stroke="currentColor" strokeWidth="1.4" strokeLinecap="round" />
    </svg>
  )
}

export function AlignMark({ className = 'h-4 w-4' }: IconProps) {
  return (
    <svg viewBox="0 0 20 20" fill="none" className={className} aria-hidden="true">
      <path d="M4 16V11M8 16V6M12 16V9M16 16V4" stroke="currentColor" strokeWidth="1.6" strokeLinecap="round" />
      <path d="M3 16H17" stroke="currentColor" strokeWidth="1.2" strokeLinecap="round" opacity="0.5" />
    </svg>
  )
}

export function LayersMark({ className = 'h-4 w-4' }: IconProps) {
  return (
    <svg viewBox="0 0 20 20" fill="none" className={className} aria-hidden="true">
      <path d="M3.5 7.5L10 4L16.5 7.5L10 11L3.5 7.5Z" stroke="currentColor" strokeWidth="1.4" strokeLinejoin="round" />
      <path d="M3.5 11.5L10 15L16.5 11.5" stroke="currentColor" strokeWidth="1.4" strokeLinecap="round" strokeLinejoin="round" opacity="0.65" />
    </svg>
  )
}

export function CaliperMark({ className = 'h-4 w-4' }: IconProps) {
  return (
    <svg viewBox="0 0 20 20" fill="none" className={className} aria-hidden="true">
      <path d="M3 6H17M5 6V12M15 6V10M8.5 6V9M11.5 6V9" stroke="currentColor" strokeWidth="1.4" strokeLinecap="round" />
      <path d="M5 14.5H15M5 14.5L7 13M15 14.5L13 13" stroke="currentColor" strokeWidth="1.4" strokeLinecap="round" strokeLinejoin="round" />
    </svg>
  )
}

export function ScatterMark({ className = 'h-4 w-4' }: IconProps) {
  return (
    <svg viewBox="0 0 20 20" fill="none" className={className} aria-hidden="true">
      <path d="M3.5 16.5L16.5 3.5" stroke="currentColor" strokeWidth="1.2" strokeDasharray="2 2" opacity="0.55" />
      <circle cx="6.5" cy="12" r="1.5" fill="currentColor" />
      <circle cx="10" cy="10.5" r="1.5" fill="currentColor" />
      <circle cx="13.5" cy="6.5" r="1.5" fill="currentColor" />
      <circle cx="11.5" cy="13" r="1.2" stroke="currentColor" strokeWidth="1.2" />
    </svg>
  )
}

export function NotebookMark({ className = 'h-4 w-4' }: IconProps) {
  return (
    <svg viewBox="0 0 20 20" fill="none" className={className} aria-hidden="true">
      <rect x="4" y="3" width="12" height="14" rx="1.6" stroke="currentColor" strokeWidth="1.4" />
      <path d="M7.5 7H12.5M7.5 10H12.5M7.5 13H10.5" stroke="currentColor" strokeWidth="1.3" strokeLinecap="round" />
    </svg>
  )
}

export function DieMark({ className = 'h-4 w-4' }: IconProps) {
  return (
    <svg viewBox="0 0 20 20" fill="none" className={className} aria-hidden="true">
      <rect x="5" y="5" width="10" height="10" rx="1.5" stroke="currentColor" strokeWidth="1.4" />
      <rect x="8" y="8" width="4" height="4" rx="0.5" fill="currentColor" opacity="0.8" />
      <path d="M8 3V5M12 3V5M8 15V17M12 15V17M3 8H5M3 12H5M15 8H17M15 12H17" stroke="currentColor" strokeWidth="1.3" strokeLinecap="round" />
    </svg>
  )
}

export function InversionMark({ className = 'h-4 w-4' }: IconProps) {
  return (
    <svg viewBox="0 0 20 20" fill="none" className={className} aria-hidden="true">
      <path d="M4 13L8.5 8.5L11.5 11.5L16 5.5" stroke="currentColor" strokeWidth="1.5" strokeLinecap="round" strokeLinejoin="round" />
      <circle cx="8.5" cy="8.5" r="1.4" fill="currentColor" />
      <circle cx="11.5" cy="11.5" r="1.4" stroke="currentColor" strokeWidth="1.2" />
    </svg>
  )
}

export function ArrowRightMark({ className = 'h-3.5 w-3.5' }: IconProps) {
  return (
    <svg viewBox="0 0 16 16" fill="none" className={className} aria-hidden="true">
      <path d="M3 8H13M9.5 4.5L13 8L9.5 11.5" stroke="currentColor" strokeWidth="1.4" strokeLinecap="round" strokeLinejoin="round" />
    </svg>
  )
}
