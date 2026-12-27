import React, { useEffect, useState } from 'react'
import { NavLink, useLocation } from 'react-router-dom'
import { motion, AnimatePresence } from 'framer-motion'
import { Menu, Moon, Sun, X } from 'lucide-react'
import {
  AlignMark,
  BenchMark,
  CaliperMark,
  DieMark,
  LayersMark,
  LogoMark,
  NotebookMark,
  OverviewMark,
  ScatterMark,
} from './Icons'
import { cn } from './ui'

const NAV_ITEMS = [
  { to: '/', label: 'Overview', icon: OverviewMark },
  { to: '/benchmarks', label: 'Benchmark Lab', icon: BenchMark },
  { to: '/alignment', label: 'Alignment Explorer', icon: AlignMark },
  { to: '/models', label: 'Model Analyzer', icon: LayersMark },
  { to: '/optimizer', label: 'Optimizer', icon: CaliperMark },
  { to: '/predictor', label: 'Prediction Lab', icon: ScatterMark },
  { to: '/workspace', label: 'Workspace', icon: NotebookMark },
  { to: '/system', label: 'System', icon: DieMark },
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
    <div className="flex min-h-screen flex-col bg-[var(--bg)] text-[var(--text)]">
      {/* Clean hairline top bar — notebook/press feel */}
      <header
        className="sticky top-0 z-40 border-b border-[var(--border)] backdrop-blur-md"
        style={{ backgroundColor: 'var(--surface-topbar)' }}
      >
        <div className="mx-auto flex h-14 max-w-[1380px] items-center justify-between gap-4 px-4 sm:px-7">
          <NavLink to="/" className="flex shrink-0 items-center gap-2.5 text-[var(--heading)]">
            <LogoMark className="h-5 w-5 text-[#867070] dark:text-[#D5B4B4]" />
            <span className="font-serif-display text-[19px] tracking-[-0.015em]">TensorFit</span>
          </NavLink>

          <nav aria-label="Primary navigation" className="hidden items-center gap-0.5 lg:flex">
            {NAV_ITEMS.map(({ to, label, icon: Icon }) => (
              <NavLink
                key={to}
                to={to}
                end={to === '/'}
                className={({ isActive }) =>
                  cn(
                    'flex items-center gap-1.5 whitespace-nowrap rounded-md px-2.5 py-1.5 text-[12.5px] font-medium transition-colors',
                    isActive
                      ? 'bg-[#F5EBEB] dark:bg-[#282020] text-[#4E3E3E] dark:text-[#F5EBEB] border border-[#E4D0D0] dark:border-[#E4D0D0]/20'
                      : 'border border-transparent text-[var(--text-muted)] hover:text-[var(--heading)] hover:bg-[#F5EBEB]/60 dark:hover:bg-[#282020]/70',
                  )
                }
              >
                <Icon className="h-3.5 w-3.5 shrink-0 opacity-85" />
                <span>{label}</span>
              </NavLink>
            ))}
          </nav>

          <div className="flex shrink-0 items-center gap-2">
            <button
              onClick={() => setDark((d) => !d)}
              aria-label="Toggle color theme"
              className="inline-flex h-8 items-center gap-1.5 rounded-md border border-[var(--border)] bg-[var(--surface)] px-2.5 text-xs font-medium text-[var(--heading)] hover:bg-[#F5EBEB] dark:hover:bg-[#282020] cursor-pointer"
            >
              {dark ? <Sun className="h-3.5 w-3.5 text-[#D5B4B4]" /> : <Moon className="h-3.5 w-3.5 text-[#867070]" />}
              <span className="hidden sm:inline">{dark ? 'Light' : 'Dark'}</span>
            </button>

            <button
              onClick={() => setMobileOpen(true)}
              aria-label="Open navigation menu"
              className="inline-flex h-8 w-8 items-center justify-center rounded-md border border-[var(--border)] bg-[var(--surface)] text-[var(--heading)] lg:hidden cursor-pointer"
            >
              <Menu className="h-4 w-4" />
            </button>
          </div>
        </div>
      </header>

      <AnimatePresence>
        {mobileOpen && (
          <div className="fixed inset-0 z-50 flex justify-end lg:hidden">
            <motion.div
              initial={{ opacity: 0 }}
              animate={{ opacity: 1 }}
              exit={{ opacity: 0 }}
              className="fixed inset-0 bg-[#3A2E2E]/30 backdrop-blur-[2px]"
              onClick={() => setMobileOpen(false)}
            />
            <motion.aside
              initial={{ x: 280 }}
              animate={{ x: 0 }}
              exit={{ x: 280 }}
              transition={{ duration: 0.22, ease: [0.16, 1, 0.3, 1] }}
              className="relative z-10 flex w-68 flex-col border-l border-[var(--border)] bg-[var(--surface)] p-5"
            >
              <div className="mb-5 flex items-center justify-between pb-3 border-b border-[var(--border)]">
                <span className="font-serif-display text-lg text-[var(--heading)]">TensorFit</span>
                <button
                  onClick={() => setMobileOpen(false)}
                  aria-label="Close navigation menu"
                  className="rounded-md p-1.5 text-[var(--text-muted)] cursor-pointer"
                >
                  <X className="h-4 w-4" />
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
                        'flex items-center gap-2.5 rounded-md px-3 py-2.5 text-sm font-medium',
                        isActive
                          ? 'bg-[#F5EBEB] dark:bg-[#282020] text-[#4E3E3E] dark:text-[#F5EBEB] border border-[#E4D0D0] dark:border-[#E4D0D0]/20'
                          : 'text-[var(--text-muted)] hover:bg-[#F5EBEB]/60',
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

      <main className="mx-auto w-full max-w-[1380px] flex-1 px-4 py-8 sm:px-7 sm:py-10">
        <AnimatePresence mode="wait">
          <motion.div
            key={location.pathname}
            initial={{ opacity: 0, y: 4 }}
            animate={{ opacity: 1, y: 0 }}
            exit={{ opacity: 0 }}
            transition={{ duration: 0.16 }}
          >
            {children}
          </motion.div>
        </AnimatePresence>
      </main>

      <footer className="border-t border-[var(--border)] py-5">
        <div className="mx-auto flex max-w-[1380px] flex-wrap items-center justify-between gap-2 px-4 text-xs text-[var(--text-muted)] sm:px-7">
          <span className="font-serif-display text-sm text-[var(--heading)]">TensorFit</span>
          <span className="font-mono text-[11px]">v0.1.0 · MIT License</span>
        </div>
      </footer>
    </div>
  )
}
