import React, { useEffect, useState } from 'react'
import { NavLink, useLocation } from 'react-router-dom'
import { motion, AnimatePresence } from 'framer-motion'
import {
  Activity,
  BarChart3,
  Cpu,
  FlaskConical,
  Layers,
  Menu,
  Moon,
  Sparkles,
  Sun,
  TrendingUp,
  BookOpen,
  X,
} from 'lucide-react'
import { cn } from './ui'

const NAV_ITEMS = [
  { to: '/', label: 'Overview', icon: Activity },
  { to: '/benchmarks', label: 'Benchmark Lab', icon: FlaskConical },
  { to: '/alignment', label: 'Alignment Explorer', icon: BarChart3 },
  { to: '/models', label: 'Model Analyzer', icon: Layers },
  { to: '/optimizer', label: 'Arch Optimizer', icon: Sparkles },
  { to: '/predictor', label: 'Prediction Lab', icon: TrendingUp },
  { to: '/workspace', label: 'Research Workspace', icon: BookOpen },
  { to: '/system', label: 'System Info', icon: Cpu },
]

export function Layout({ children }: { children: React.ReactNode }) {
  const [dark, setDark] = useState(() => {
    try {
      return typeof localStorage !== 'undefined' && localStorage.getItem('tf-theme') === 'dark'
    } catch {
      return false
    }
  })
  const [mobileOpen, setMobileOpen] = useState(false)
  const location = useLocation()

  useEffect(() => {
    document.documentElement.classList.toggle('dark', dark)
    try {
      if (typeof localStorage !== 'undefined') {
        localStorage.setItem('tf-theme', dark ? 'dark' : 'light')
      }
    } catch {
      // ignore storage errors in restricted contexts
    }
  }, [dark])

  return (
    <div className="flex min-h-screen bg-[var(--bg)] text-[var(--text)]">
      {/* Desktop Sidebar */}
      <aside className="hidden w-64 shrink-0 flex-col border-r border-[var(--border)] bg-[var(--surface)] lg:flex">
        <div className="flex h-16 items-center gap-3 border-b border-[var(--border)] px-5">
          <div className="flex h-9 w-9 items-center justify-center rounded-xl bg-[var(--lavender-soft)] text-[var(--lavender-ink)]">
            <Cpu className="h-5 w-5" />
          </div>
          <div>
            <div className="text-sm font-bold tracking-tight">TensorFit</div>
            <div className="font-mono text-[10px] text-[var(--text-muted)]">ML Systems Lab</div>
          </div>
        </div>
        <nav className="flex-1 space-y-1 p-3">
          {NAV_ITEMS.map(({ to, label, icon: Icon }) => (
            <NavLink
              key={to}
              to={to}
              end={to === '/'}
              className={({ isActive }) =>
                cn(
                  'flex items-center gap-3 rounded-xl px-3.5 py-2.5 text-sm font-medium transition-colors',
                  isActive
                    ? 'bg-[var(--lavender-soft)] text-[var(--lavender-ink)]'
                    : 'text-[var(--text-muted)] hover:bg-[var(--surface-subtle)] hover:text-[var(--text)]',
                )
              }
            >
              <Icon className="h-4 w-4 shrink-0" />
              <span>{label}</span>
            </NavLink>
          ))}
        </nav>
        <div className="border-t border-[var(--border)] p-4">
          <button
            onClick={() => setDark((d) => !d)}
            className="flex w-full items-center justify-between rounded-xl border border-[var(--border)] bg-[var(--surface-subtle)] px-3 py-2 text-xs font-medium text-[var(--text)] hover:opacity-90 cursor-pointer"
          >
            <span>{dark ? 'Dark pastel' : 'Light pastel'}</span>
            {dark ? <Sun className="h-4 w-4 text-[var(--peach-ink)]" /> : <Moon className="h-4 w-4 text-[var(--lavender-ink)]" />}
          </button>
          <p className="mt-3 text-[11px] leading-relaxed text-[var(--text-muted)]">
            All metrics are empirically measured. Analytical estimates are labeled explicitly.
          </p>
        </div>
      </aside>

      {/* Mobile Header */}
      <div className="flex flex-1 flex-col min-w-0">
        <header className="flex h-14 items-center justify-between border-b border-[var(--border)] bg-[var(--surface)] px-4 lg:hidden">
          <div className="flex items-center gap-2.5">
            <button onClick={() => setMobileOpen(true)} className="rounded-lg p-1.5 hover:bg-[var(--surface-subtle)]">
              <Menu className="h-5 w-5" />
            </button>
            <span className="text-sm font-bold">TensorFit</span>
          </div>
          <button
            onClick={() => setDark((d) => !d)}
            className="rounded-lg border border-[var(--border)] p-1.5"
            aria-label="Toggle theme"
          >
            {dark ? <Sun className="h-4 w-4" /> : <Moon className="h-4 w-4" />}
          </button>
        </header>

        {/* Mobile Drawer */}
        <AnimatePresence>
          {mobileOpen && (
            <div className="fixed inset-0 z-50 flex lg:hidden">
              <motion.div
                initial={{ opacity: 0 }}
                animate={{ opacity: 1 }}
                exit={{ opacity: 0 }}
                className="fixed inset-0 bg-black/30"
                onClick={() => setMobileOpen(false)}
              />
              <motion.aside
                initial={{ x: -260 }}
                animate={{ x: 0 }}
                exit={{ x: -260 }}
                transition={{ duration: 0.2 }}
                className="relative z-10 flex w-64 flex-col bg-[var(--surface)] p-4 shadow-xl"
              >
                <div className="mb-4 flex items-center justify-between">
                  <span className="text-sm font-bold">TensorFit</span>
                  <button onClick={() => setMobileOpen(false)} className="rounded-lg p-1">
                    <X className="h-5 w-5" />
                  </button>
                </div>
                <nav className="space-y-1">
                  {NAV_ITEMS.map(({ to, label, icon: Icon }) => (
                    <NavLink
                      key={to}
                      to={to}
                      end={to === '/'}
                      onClick={() => setMobileOpen(false)}
                      className={({ isActive }) =>
                        cn(
                          'flex items-center gap-3 rounded-xl px-3 py-2 text-sm font-medium',
                          isActive
                            ? 'bg-[var(--lavender-soft)] text-[var(--lavender-ink)]'
                            : 'text-[var(--text-muted)]',
                        )
                      }
                    >
                      <Icon className="h-4 w-4" />
                      {label}
                    </NavLink>
                  ))}
                </nav>
              </motion.aside>
            </div>
          )}
        </AnimatePresence>

        {/* Main content */}
        <main className="mx-auto w-full max-w-[1400px] flex-1 px-5 py-6 sm:px-8">
          <AnimatePresence mode="wait">
            <motion.div
              key={location.pathname}
              initial={{ opacity: 0, y: 6 }}
              animate={{ opacity: 1, y: 0 }}
              exit={{ opacity: 0, y: -4 }}
              transition={{ duration: 0.16 }}
            >
              {children}
            </motion.div>
          </AnimatePresence>
        </main>
      </div>
    </div>
  )
}
