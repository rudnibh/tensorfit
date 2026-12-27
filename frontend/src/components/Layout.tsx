import React, { useEffect, useState } from 'react'
import { NavLink, useLocation } from 'react-router-dom'
import { motion, AnimatePresence } from 'framer-motion'
import {
  Activity,
  BarChart3,
  BookOpen,
  Cpu,
  FlaskConical,
  Layers,
  Menu,
  Moon,
  Sparkles,
  Sun,
  TrendingUp,
  X,
} from 'lucide-react'
import { cn } from './ui'

const NAV_ITEMS = [
  { to: '/', label: 'Overview', icon: Activity },
  { to: '/benchmarks', label: 'Benchmark Lab', icon: FlaskConical },
  { to: '/alignment', label: 'Alignment Explorer', icon: BarChart3 },
  { to: '/models', label: 'Model Analyzer', icon: Layers },
  { to: '/optimizer', label: 'Optimizer', icon: Sparkles },
  { to: '/predictor', label: 'Prediction Lab', icon: TrendingUp },
  { to: '/workspace', label: 'Workspace', icon: BookOpen },
  { to: '/system', label: 'System', icon: Cpu },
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
      // ignore restricted storage contexts
    }
  }, [dark])

  return (
    <div className="relative flex min-h-screen flex-col bg-[var(--bg)] text-[var(--text)]">
      {/* Subtle Apple-inspired ambient mesh gradient backdrop */}
      <div className="tf-mesh-bg" aria-hidden="true" />

      {/* Sticky translucent frosted top navigation bar */}
      <header
        className="sticky top-0 z-40 border-b border-[var(--border)] backdrop-blur-2xl backdrop-saturate-150"
        style={{ backgroundColor: 'var(--surface-topbar)' }}
      >
        <div className="mx-auto flex h-16 max-w-[1440px] items-center justify-between gap-4 px-4 sm:px-8">
          {/* Brand mark */}
          <NavLink to="/" className="flex shrink-0 items-center gap-3 rounded-xl py-1 pr-2">
            <div
              className="flex h-9 w-9 items-center justify-center rounded-xl text-white shadow-sm"
              style={{
                background: 'linear-gradient(135deg, #1D356D 0%, #52366F 50%, #86396E 85%, #C23E73 100%)',
              }}
            >
              <Cpu className="h-4 w-4" />
            </div>
            <div className="leading-tight">
              <div className="text-[15px] font-semibold tracking-[-0.02em] text-[var(--heading)]">
                TensorFit
              </div>
              <div className="hidden font-mono text-[10px] text-[var(--text-muted)] sm:block">
                Hardware-Aware Lab
              </div>
            </div>
          </NavLink>

          {/* Desktop centered pill segmented nav */}
          <nav
            aria-label="Primary navigation"
            className="no-scrollbar hidden items-center gap-0.5 overflow-x-auto rounded-full border border-[var(--border)] bg-[var(--surface-subtle)] p-1 xl:flex"
          >
            {NAV_ITEMS.map(({ to, label, icon: Icon }) => (
              <NavLink
                key={to}
                to={to}
                end={to === '/'}
                className={({ isActive }) =>
                  cn(
                    'flex items-center gap-1.5 whitespace-nowrap rounded-full px-3.5 py-1.5 text-xs font-medium transition-all duration-200',
                    isActive
                      ? 'bg-[#52366F] text-white shadow-sm'
                      : 'text-[var(--text-muted)] hover:bg-[#86396E]/10 hover:text-[var(--heading)]',
                  )
                }
              >
                <Icon className="h-3.5 w-3.5 shrink-0" />
                <span>{label}</span>
              </NavLink>
            ))}
          </nav>

          {/* Right actions */}
          <div className="flex shrink-0 items-center gap-2">
            <button
              onClick={() => setDark((d) => !d)}
              aria-label="Toggle color theme"
              className="inline-flex h-9 items-center gap-2 rounded-full border border-[var(--border-strong)] bg-[var(--surface)] px-3.5 text-xs font-medium text-[var(--text)] shadow-sm backdrop-blur-md transition-all duration-200 hover:border-[#86396E]/50 active:scale-[0.96] cursor-pointer"
            >
              {dark ? (
                <>
                  <Sun className="h-3.5 w-3.5 text-[#C23E73]" />
                  <span className="hidden sm:inline">Light</span>
                </>
              ) : (
                <>
                  <Moon className="h-3.5 w-3.5 text-[#52366F]" />
                  <span className="hidden sm:inline">Dark</span>
                </>
              )}
            </button>

            <button
              onClick={() => setMobileOpen(true)}
              aria-label="Open navigation menu"
              className="inline-flex h-9 w-9 items-center justify-center rounded-full border border-[var(--border-strong)] bg-[var(--surface)] text-[var(--heading)] xl:hidden cursor-pointer active:scale-[0.96]"
            >
              <Menu className="h-4 w-4" />
            </button>
          </div>
        </div>
      </header>

      {/* Mobile / Tablet frosted drawer */}
      <AnimatePresence>
        {mobileOpen && (
          <div className="fixed inset-0 z-50 flex justify-end xl:hidden">
            <motion.div
              initial={{ opacity: 0 }}
              animate={{ opacity: 1 }}
              exit={{ opacity: 0 }}
              transition={{ duration: 0.2 }}
              className="fixed inset-0 bg-[#0B0D14]/45 backdrop-blur-sm"
              onClick={() => setMobileOpen(false)}
            />
            <motion.aside
              initial={{ x: 300 }}
              animate={{ x: 0 }}
              exit={{ x: 300 }}
              transition={{ duration: 0.3, ease: [0.16, 1, 0.3, 1] }}
              className="relative z-10 flex w-72 flex-col border-l border-[var(--border)] bg-[var(--surface-solid)]/95 p-5 shadow-2xl backdrop-blur-2xl"
            >
              <div className="mb-6 flex items-center justify-between">
                <span className="text-base font-semibold tracking-tight text-[var(--heading)]">
                  TensorFit
                </span>
                <button
                  onClick={() => setMobileOpen(false)}
                  aria-label="Close navigation menu"
                  className="rounded-full p-2 text-[var(--text-muted)] hover:bg-[var(--surface-subtle)] cursor-pointer"
                >
                  <X className="h-5 w-5" />
                </button>
              </div>
              <nav className="space-y-1.5">
                {NAV_ITEMS.map(({ to, label, icon: Icon }) => (
                  <NavLink
                    key={to}
                    to={to}
                    end={to === '/'}
                    onClick={() => setMobileOpen(false)}
                    className={({ isActive }) =>
                      cn(
                        'flex items-center gap-3 rounded-2xl px-4 py-3 text-sm font-medium transition-all',
                        isActive
                          ? 'bg-[#52366F] text-white shadow-sm'
                          : 'text-[var(--text-muted)] hover:bg-[#86396E]/10 hover:text-[var(--heading)]',
                      )
                    }
                  >
                    <Icon className="h-4 w-4 shrink-0" />
                    <span>{label}</span>
                  </NavLink>
                ))}
              </nav>
            </motion.aside>
          </div>
        )}
      </AnimatePresence>

      {/* Main page canvas */}
      <main className="relative z-10 mx-auto w-full max-w-[1440px] flex-1 px-4 py-8 sm:px-8 sm:py-10">
        <AnimatePresence mode="wait">
          <motion.div
            key={location.pathname}
            initial={{ opacity: 0, y: 10 }}
            animate={{ opacity: 1, y: 0 }}
            exit={{ opacity: 0, y: -6 }}
            transition={{ duration: 0.28, ease: [0.16, 1, 0.3, 1] }}
          >
            {children}
          </motion.div>
        </AnimatePresence>
      </main>

      {/* Subtle footer */}
      <footer className="relative z-10 border-t border-[var(--border)] py-5">
        <div className="mx-auto flex max-w-[1440px] flex-wrap items-center justify-between gap-2 px-4 text-xs text-[var(--text-muted)] sm:px-8">
          <span>TensorFit · Empirical ML Systems Research Platform</span>
          <span className="font-mono">Measured hardware telemetry · Zero fabricated metrics</span>
        </div>
      </footer>
    </div>
  )
}
