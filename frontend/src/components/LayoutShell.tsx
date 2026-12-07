import React, { useState } from 'react'
import { AnimatePresence, motion } from 'framer-motion'
import {
  BarChart3,
  Bot,
  ChevronLeft,
  ChevronRight,
  Database,
  History,
  LayoutDashboard,
  Menu,
  Moon,
  ScanSearch,
  Settings,
  Sun,
  X,
  CheckCircle2,
  AlertTriangle,
  AlertCircle,
  Info,
} from 'lucide-react'
import { CandleLogo } from './CandleLogo'
import { useApp } from '../context/AppContext'
import { tFor } from '../i18n/translations'
import type { WorkspaceId } from '../types/candle'

interface NavItem {
  id: WorkspaceId
  labelKey: keyof ReturnType<typeof tFor>['nav']
  icon: React.FC<{ className?: string }>
  group: 'workspace' | 'insights' | 'system'
}

const NAV_ITEMS: NavItem[] = [
  { id: 'overview', labelKey: 'overview', icon: LayoutDashboard, group: 'workspace' },
  { id: 'scan', labelKey: 'scan', icon: ScanSearch, group: 'workspace' },
  { id: 'assistant', labelKey: 'assistant', icon: Bot, group: 'workspace' },
  { id: 'history', labelKey: 'history', icon: History, group: 'insights' },
  { id: 'analytics', labelKey: 'analytics', icon: BarChart3, group: 'insights' },
  { id: 'model', labelKey: 'model', icon: Database, group: 'insights' },
  { id: 'settings', labelKey: 'settings', icon: Settings, group: 'system' },
]

export const LayoutShell: React.FC<{ children: React.ReactNode }> = ({ children }) => {
  const { theme, toggleTheme, lang, setLang, workspace, setWorkspace, health, toasts, dismissToast } = useApp()
  const t = tFor(lang)
  const [collapsed, setCollapsed] = useState(false)
  const [mobileOpen, setMobileOpen] = useState(false)

  const currentItem = NAV_ITEMS.find((n) => n.id === workspace)!

  const renderSidebarBody = (isMobile = false) => (
    <div className="flex h-full flex-col justify-between p-3">
      <div>
        {/* Brand header */}
        <div className="mb-6 flex items-center justify-between px-2 pt-1">
          <div className="flex items-center gap-3 overflow-hidden">
            <CandleLogo size={34} className="shrink-0" />
            {(!collapsed || isMobile) && (
              <div className="min-w-0">
                <div className="text-base font-semibold tracking-tight text-[var(--text-primary)]">
                  {t.brandName}
                </div>
                <div className="truncate text-[11px] text-[var(--text-secondary)]">{t.tagline}</div>
              </div>
            )}
          </div>
          {!isMobile && (
            <button
              type="button"
              onClick={() => setCollapsed((c) => !c)}
              className="rounded-lg p-1.5 text-[var(--text-secondary)] transition hover:bg-[var(--bg-elevated)] hover:text-[var(--text-primary)]"
              aria-label="Toggle sidebar"
            >
              {collapsed ? <ChevronRight className="h-4 w-4" /> : <ChevronLeft className="h-4 w-4" />}
            </button>
          )}
          {isMobile && (
            <button
              type="button"
              onClick={() => setMobileOpen(false)}
              className="rounded-lg p-1.5 text-[var(--text-secondary)] hover:bg-[var(--bg-elevated)]"
              aria-label="Close navigation"
            >
              <X className="h-5 w-5" />
            </button>
          )}
        </div>

        {/* Navigation groups */}
        {(['workspace', 'insights', 'system'] as const).map((grp) => (
          <div key={grp} className="mb-5">
            {(!collapsed || isMobile) && (
              <div className="mb-1.5 px-3 text-[11px] font-semibold uppercase tracking-wider text-[var(--text-secondary)]">
                {t.groups[grp]}
              </div>
            )}
            <nav className="space-y-1">
              {NAV_ITEMS.filter((n) => n.group === grp).map((item) => {
                const Icon = item.icon
                const active = workspace === item.id
                return (
                  <button
                    key={item.id}
                    type="button"
                    onClick={() => {
                      setWorkspace(item.id)
                      setMobileOpen(false)
                    }}
                    title={collapsed && !isMobile ? t.nav[item.labelKey] : undefined}
                    className={`group relative flex w-full items-center gap-3 rounded-xl px-3 py-2.5 text-sm font-medium transition-all duration-150 ${
                      active
                        ? 'bg-[var(--bg-elevated)] text-[var(--text-primary)] shadow-sm ring-1 ring-[var(--border-subtle)]'
                        : 'text-[var(--text-secondary)] hover:bg-[var(--bg-elevated)]/60 hover:text-[var(--text-primary)]'
                    }`}
                  >
                    {active && (
                      <span className="h-4 w-1 rounded-full bg-[var(--accent-amber)]" aria-hidden="true" />
                    )}
                    <Icon
                      className={`h-4 w-4 shrink-0 ${
                        active ? 'text-[var(--accent-amber)]' : 'text-[var(--text-secondary)] group-hover:text-[var(--text-primary)]'
                      }`}
                    />
                    {(!collapsed || isMobile) && <span className="truncate">{t.nav[item.labelKey]}</span>}
                  </button>
                )
              })}
            </nav>
          </div>
        ))}
      </div>

      {/* Compact system status card */}
      <div className="rounded-xl border border-[var(--border-subtle)] bg-[var(--bg-secondary)] p-3 text-xs">
        {(!collapsed || isMobile) ? (
          <div className="space-y-2">
            <div className="flex items-center justify-between">
              <span className="text-[var(--text-secondary)]">{t.status.backend}</span>
              <span className={`font-medium ${health ? 'text-[var(--semantic-success)]' : 'text-[var(--semantic-error)]'}`}>
                {health ? t.status.online : t.status.offline}
              </span>
            </div>
            <div className="flex items-center justify-between">
              <span className="text-[var(--text-secondary)]">{t.status.model}</span>
              <span className={`font-medium ${health?.model_loaded ? 'text-[var(--accent-teal)]' : 'text-[var(--semantic-warning)]'}`}>
                {health ? (health.model_loaded ? t.status.real : t.status.mock) : '—'}
              </span>
            </div>
            <div className="flex items-center justify-between">
              <span className="text-[var(--text-secondary)]">{t.status.rag}</span>
              <span className="font-medium text-[var(--text-primary)]">
                {health ? (health.retrieval_mode === 'hybrid' ? t.status.hybrid : t.status.fallback) : '—'}
              </span>
            </div>
            <div className="flex items-center justify-between">
              <span className="text-[var(--text-secondary)]">{t.status.gemini}</span>
              <span className={`font-medium ${health?.gemini_key ? 'text-[var(--semantic-info)]' : 'text-[var(--text-secondary)]'}`}>
                {health ? (health.gemini_key ? t.status.configured : t.status.unavailable) : '—'}
              </span>
            </div>
          </div>
        ) : (
          <div className="flex flex-col items-center gap-2">
            <span
              className={`h-2.5 w-2.5 rounded-full ${health ? 'bg-[var(--semantic-success)]' : 'bg-[var(--semantic-error)]'}`}
              title={health ? t.status.online : t.status.offline}
            />
          </div>
        )}
      </div>
    </div>
  )

  return (
    <div className="flex min-h-screen bg-[var(--bg-main)] text-[var(--text-primary)]">
      {/* Desktop Sidebar */}
      <aside
        className={`hidden shrink-0 border-e border-[var(--border-subtle)] bg-[var(--bg-secondary)]/85 transition-all duration-200 lg:block ${
          collapsed ? 'w-[74px]' : 'w-[252px]'
        }`}
      >
        <div className="sticky top-0 h-screen overflow-y-auto">{renderSidebarBody(false)}</div>
      </aside>

      {/* Mobile Drawer */}
      <AnimatePresence>
        {mobileOpen && (
          <div className="fixed inset-0 z-50 flex lg:hidden">
            <motion.div
              initial={{ opacity: 0 }}
              animate={{ opacity: 1 }}
              exit={{ opacity: 0 }}
              onClick={() => setMobileOpen(false)}
              className="fixed inset-0 bg-black/60 backdrop-blur-xs"
            />
            <motion.aside
              initial={{ x: lang === 'ar' ? 280 : -280 }}
              animate={{ x: 0 }}
              exit={{ x: lang === 'ar' ? 280 : -280 }}
              transition={{ duration: 0.22 }}
              className="relative z-10 h-full w-72 border-e border-[var(--border-subtle)] bg-[var(--bg-secondary)]"
            >
              {renderSidebarBody(true)}
            </motion.aside>
          </div>
        )}
      </AnimatePresence>

      {/* Main Content Area */}
      <div className="flex min-w-0 flex-1 flex-col">
        {/* Top Bar */}
        <header className="sticky top-0 z-30 flex h-16 items-center justify-between border-b border-[var(--border-subtle)] bg-[var(--bg-main)]/85 px-4 backdrop-blur-md lg:px-8">
          <div className="flex items-center gap-3">
            <button
              type="button"
              onClick={() => setMobileOpen(true)}
              className="rounded-lg border border-[var(--border-subtle)] p-2 text-[var(--text-secondary)] hover:bg-[var(--bg-elevated)] lg:hidden"
              aria-label="Open menu"
            >
              <Menu className="h-5 w-5" />
            </button>
            <div>
              <div className="text-[11px] font-medium uppercase tracking-wider text-[var(--text-secondary)]">
                {t.groups[currentItem.group]}
              </div>
              <h1 className="text-base font-semibold tracking-tight sm:text-lg">
                {t.nav[currentItem.labelKey]}
              </h1>
            </div>
          </div>

          <div className="flex items-center gap-2 sm:gap-3">
            {/* Compact Status Badge */}
            <div className="hidden items-center gap-2 rounded-full border border-[var(--border-subtle)] bg-[var(--bg-surface)] px-3 py-1.5 text-xs md:flex">
              <span
                className={`h-2 w-2 rounded-full ${
                  !health
                    ? 'bg-[var(--semantic-error)]'
                    : health.model_loaded
                      ? 'bg-[var(--semantic-success)]'
                      : 'bg-[var(--semantic-warning)]'
                }`}
              />
              <span className="text-[var(--text-secondary)]">
                {!health ? t.status.offline : health.model_loaded ? t.status.real : t.status.mock}
              </span>
              <span className="text-[var(--border-subtle)]">•</span>
              <span className="tabular-nums text-[var(--text-secondary)]">
                {health ? `${health.knowledge_chunks.toLocaleString()} chunks` : '—'}
              </span>
            </div>

            {workspace !== 'scan' && (
              <button
                type="button"
                onClick={() => setWorkspace('scan')}
                className="hidden items-center gap-1.5 rounded-xl bg-[var(--accent-amber)] px-3.5 py-2 text-xs font-semibold text-[#080D14] transition hover:brightness-105 active:scale-[0.98] sm:inline-flex"
              >
                <ScanSearch className="h-3.5 w-3.5" />
                {t.common.startScan}
              </button>
            )}

            {workspace !== 'assistant' && (
              <button
                type="button"
                onClick={() => setWorkspace('assistant')}
                className="hidden items-center gap-1.5 rounded-xl border border-[var(--border-subtle)] bg-[var(--bg-surface)] px-3 py-2 text-xs font-medium text-[var(--text-primary)] transition hover:bg-[var(--bg-elevated)] md:inline-flex"
              >
                <Bot className="h-3.5 w-3.5 text-[var(--accent-teal)]" />
                {t.common.askAi}
              </button>
            )}

            <button
              type="button"
              onClick={() => setLang(lang === 'en' ? 'ar' : 'en')}
              className="rounded-xl border border-[var(--border-subtle)] bg-[var(--bg-surface)] px-2.5 py-2 text-xs font-semibold text-[var(--text-primary)] transition hover:bg-[var(--bg-elevated)]"
              aria-label="Toggle language"
            >
              {lang === 'en' ? 'العربية' : 'EN'}
            </button>

            <button
              type="button"
              onClick={toggleTheme}
              className="rounded-xl border border-[var(--border-subtle)] bg-[var(--bg-surface)] p-2 text-[var(--text-secondary)] transition hover:bg-[var(--bg-elevated)] hover:text-[var(--text-primary)]"
              aria-label="Toggle theme"
            >
              {theme === 'dark' ? <Sun className="h-4 w-4 text-[var(--accent-amber)]" /> : <Moon className="h-4 w-4" />}
            </button>
          </div>
        </header>

        {/* Page Body */}
        <main className="mx-auto w-full max-w-[1440px] flex-1 p-4 sm:p-6 lg:p-8">{children}</main>
      </div>

      {/* Toast Stack */}
      <div className="pointer-events-none fixed bottom-4 end-4 z-50 flex w-80 max-w-[90vw] flex-col gap-2">
        <AnimatePresence>
          {toasts.map((toast) => {
            const Icon =
              toast.kind === 'success'
                ? CheckCircle2
                : toast.kind === 'warning'
                  ? AlertTriangle
                  : toast.kind === 'error'
                    ? AlertCircle
                    : Info
            const color =
              toast.kind === 'success'
                ? 'text-[var(--semantic-success)]'
                : toast.kind === 'warning'
                  ? 'text-[var(--semantic-warning)]'
                  : toast.kind === 'error'
                    ? 'text-[var(--semantic-error)]'
                    : 'text-[var(--semantic-info)]'
            return (
              <motion.div
                key={toast.id}
                initial={{ opacity: 0, y: 16, scale: 0.96 }}
                animate={{ opacity: 1, y: 0, scale: 1 }}
                exit={{ opacity: 0, y: 12, scale: 0.96 }}
                className="pointer-events-auto flex items-start gap-2.5 rounded-xl border border-[var(--border-subtle)] bg-[var(--bg-elevated)] p-3 shadow-lg"
              >
                <Icon className={`mt-0.5 h-4 w-4 shrink-0 ${color}`} />
                <div className="min-w-0 flex-1">
                  <div className="text-xs font-semibold text-[var(--text-primary)]">{toast.title}</div>
                  {toast.detail && <div className="mt-0.5 text-[11px] text-[var(--text-secondary)]">{toast.detail}</div>}
                </div>
                <button
                  type="button"
                  onClick={() => dismissToast(toast.id)}
                  className="text-[var(--text-secondary)] hover:text-[var(--text-primary)]"
                >
                  <X className="h-3.5 w-3.5" />
                </button>
              </motion.div>
            )
          })}
        </AnimatePresence>
      </div>
    </div>
  )
}
