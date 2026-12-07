import React, { useMemo } from 'react'
import { motion } from 'framer-motion'
import { ArrowRight, Bot, CheckCircle2, Cpu, Database, ScanSearch, Sparkles } from 'lucide-react'
import { Cell, Pie, PieChart, ResponsiveContainer, Tooltip } from 'recharts'
import { HeroCandlingIllustration } from '../components/CandleLogo'
import { useApp } from '../context/AppContext'
import { tFor } from '../i18n/translations'
import { decisionBadgeInfo, isAcceptedFertile, isAcceptedInfertile } from '../utils/decisionUi'

export const OverviewPage: React.FC = () => {
  const { lang, scans, health, messages, setWorkspace, setActiveScanId } = useApp()
  const t = tFor(lang)

  const stats = useMemo(() => {
    const total = scans.length
    const acceptedFertile = scans.filter((s) => isAcceptedFertile(s)).length
    const acceptedInfertile = scans.filter((s) => isAcceptedInfertile(s)).length
    const uncertainOrRejected = scans.filter((s) => s.detected && !s.decision_accepted).length
    const undetected = scans.filter((s) => !s.detected).length
    const rawFertile = scans.filter((s) => s.detected && s.prediction === 'Fertile').length
    const rawInfertile = scans.filter((s) => s.detected && s.prediction === 'Infertile').length
    const realCount = scans.filter((s) => !s.mock).length
    const mockCount = scans.filter((s) => s.mock).length
    const detectedConfs = scans.filter((s) => s.detected && s.confidence != null).map((s) => s.confidence!)
    const avgConf = detectedConfs.length
      ? (detectedConfs.reduce((a, b) => a + b, 0) / detectedConfs.length) * 100
      : null
    return {
      total,
      acceptedFertile,
      acceptedInfertile,
      uncertainOrRejected,
      undetected,
      rawFertile,
      rawInfertile,
      realCount,
      mockCount,
      avgConf,
    }
  }, [scans])

  const distData = [
    { name: 'Accepted Fertile', value: stats.acceptedFertile, color: '#34D399' },
    { name: 'Accepted Infertile', value: stats.acceptedInfertile, color: '#FFB65C' },
    { name: 'Inconclusive / Unverified', value: stats.uncertainOrRejected, color: '#FBBF24' },
    { name: 'No Egg', value: stats.undetected, color: '#64748B' },
  ].filter((d) => d.value > 0)

  return (
    <div className="space-y-6">
      {/* Hero Banner */}
      <motion.section
        initial={{ opacity: 0, y: 12 }}
        animate={{ opacity: 1, y: 0 }}
        transition={{ duration: 0.28 }}
        className="relative overflow-hidden rounded-2xl border border-[var(--border-subtle)] bg-gradient-to-br from-[var(--bg-surface)] via-[var(--bg-surface)] to-[var(--bg-elevated)] p-6 sm:p-8"
      >
        <div className="grid items-center gap-6 lg:grid-cols-[1.4fr_1fr]">
          <div className="space-y-4">
            <div className="inline-flex items-center gap-2 rounded-full border border-[var(--border-subtle)] bg-[var(--bg-secondary)] px-3 py-1 text-xs font-medium text-[var(--accent-amber)]">
              <Sparkles className="h-3.5 w-3.5" />
              <span>Candle AI • {t.tagline}</span>
            </div>
            <h2 className="text-2xl font-bold tracking-tight text-[var(--text-primary)] sm:text-4xl">
              {t.overview.heroTitle}
            </h2>
            <p className="max-w-2xl text-sm leading-relaxed text-[var(--text-secondary)] sm:text-base">
              {t.overview.heroSubtitle}
            </p>
            <div className="flex flex-wrap items-center gap-3 pt-1">
              <button
                type="button"
                onClick={() => setWorkspace('scan')}
                className="inline-flex items-center gap-2 rounded-xl bg-[var(--accent-amber)] px-5 py-2.5 text-sm font-semibold text-[#080D14] shadow-sm transition hover:brightness-105 active:scale-[0.98]"
              >
                <ScanSearch className="h-4 w-4" />
                {t.common.startScan}
                <ArrowRight className="h-4 w-4" />
              </button>
              <button
                type="button"
                onClick={() => setWorkspace('assistant')}
                className="inline-flex items-center gap-2 rounded-xl border border-[var(--border-subtle)] bg-[var(--bg-secondary)] px-5 py-2.5 text-sm font-medium text-[var(--text-primary)] transition hover:bg-[var(--bg-elevated)]"
              >
                <Bot className="h-4 w-4 text-[var(--accent-teal)]" />
                {t.common.askAi}
              </button>
            </div>
          </div>

          <div className="hidden justify-center lg:flex">
            <HeroCandlingIllustration className="h-56 w-auto" />
          </div>
        </div>
      </motion.section>

      {/* Session KPI Strip */}
      <div className="grid grid-cols-2 gap-4 lg:grid-cols-4">
        {[
          {
            label: t.overview.totalScans,
            value: String(stats.total),
            sub: `${stats.realCount} ${t.common.realMode} • ${stats.mockCount} ${t.common.mockMode}`,
            accent: 'text-[var(--text-primary)]',
          },
          {
            label: lang === 'ar' ? 'مخصبة مقبولة' : 'Accepted Fertile',
            value: String(stats.acceptedFertile),
            sub: `${lang === 'ar' ? 'خام الموديل' : 'Raw YOLO'}: ${stats.rawFertile}`,
            accent: 'text-[var(--semantic-success)]',
          },
          {
            label: lang === 'ar' ? 'غير مخصبة مقبولة' : 'Accepted Infertile',
            value: String(stats.acceptedInfertile),
            sub: `${lang === 'ar' ? 'خام الموديل' : 'Raw YOLO'}: ${stats.rawInfertile} • ${lang === 'ar' ? 'غير حاسم' : 'Uncertain'}: ${stats.uncertainOrRejected}`,
            accent: 'text-[var(--accent-amber)]',
          },
          {
            label: t.overview.avgConfidence,
            value: stats.avgConf !== null ? `${stats.avgConf.toFixed(1)}%` : '—',
            sub: lang === 'ar' ? 'درجة الموديل الداخلية' : 'Detector score (not probability)',
            accent: 'text-[var(--accent-teal)]',
          },
        ].map((kpi, idx) => (
          <motion.div
            key={kpi.label}
            initial={{ opacity: 0, y: 10 }}
            animate={{ opacity: 1, y: 0 }}
            transition={{ duration: 0.22, delay: idx * 0.04 }}
            className="rounded-2xl border border-[var(--border-subtle)] bg-[var(--bg-surface)] p-5"
          >
            <div className="text-xs font-medium text-[var(--text-secondary)]">{kpi.label}</div>
            <div className={`mt-2 text-2xl font-bold tabular-nums sm:text-3xl ${kpi.accent}`}>{kpi.value}</div>
            <div className="mt-1 text-[11px] text-[var(--text-secondary)]">{kpi.sub}</div>
          </motion.div>
        ))}
      </div>

      {/* Main Content Grid */}
      <div className="grid gap-6 lg:grid-cols-3">
        {/* Recent Scans */}
        <div className="rounded-2xl border border-[var(--border-subtle)] bg-[var(--bg-surface)] p-5 lg:col-span-2">
          <div className="mb-4 flex items-center justify-between">
            <h3 className="text-sm font-semibold text-[var(--text-primary)]">{t.overview.recentScans}</h3>
            {scans.length > 0 && (
              <button
                type="button"
                onClick={() => setWorkspace('history')}
                className="text-xs font-medium text-[var(--accent-teal)] hover:underline"
              >
                {t.nav.history} →
              </button>
            )}
          </div>

          {scans.length === 0 ? (
            <div className="flex flex-col items-center justify-center rounded-xl border border-dashed border-[var(--border-subtle)] bg-[var(--bg-secondary)]/50 px-6 py-10 text-center">
              <ScanSearch className="mb-3 h-8 w-8 text-[var(--text-secondary)]" />
              <div className="text-sm font-medium text-[var(--text-primary)]">{t.common.noScansYet}</div>
              <p className="mt-1 max-w-md text-xs text-[var(--text-secondary)]">{t.common.sessionScopeNote}</p>
              <button
                type="button"
                onClick={() => setWorkspace('scan')}
                className="mt-4 rounded-xl bg-[var(--accent-amber)] px-4 py-2 text-xs font-semibold text-[#080D14]"
              >
                {t.common.startScan}
              </button>
            </div>
          ) : (
            <div className="space-y-2.5">
              {scans.slice(0, 5).map((s) => (
                <div
                  key={s.scan_id}
                  onClick={() => {
                    setActiveScanId(s.scan_id)
                    setWorkspace('assistant')
                  }}
                  className="flex cursor-pointer items-center justify-between rounded-xl border border-[var(--border-subtle)] bg-[var(--bg-secondary)] p-3 transition hover:border-[var(--accent-teal)]/60"
                >
                  <div className="flex items-center gap-3">
                    <img
                      src={`data:image/jpeg;base64,${s.annotated_image_b64}`}
                      alt={s.file_name}
                      className="h-11 w-11 rounded-lg object-cover"
                    />
                    <div>
                      <div className="flex items-center gap-2 text-sm font-semibold">
                        <span>{decisionBadgeInfo(s.decision_status, lang).label}</span>
                        <span className="rounded-md bg-[var(--bg-elevated)] px-1.5 py-0.5 text-[10px] font-medium text-[var(--text-secondary)]">
                          {s.mock ? t.common.mockMode : t.common.realMode}
                        </span>
                      </div>
                      <div className="font-mono-tech text-[11px] text-[var(--text-secondary)]">
                        {s.scan_id} • {s.file_name}
                      </div>
                    </div>
                  </div>
                  <div className="text-end">
                    <div className="text-sm font-bold tabular-nums text-[var(--text-primary)]">
                      {s.confidence != null ? `${(s.confidence * 100).toFixed(0)}%` : '—'}
                    </div>
                    <div className="text-[11px] tabular-nums text-[var(--text-secondary)]">
                      {s.inference_ms.toFixed(0)} ms
                    </div>
                  </div>
                </div>
              ))}
            </div>
          )}
        </div>

        {/* Distribution + System Readiness */}
        <div className="space-y-6">
          <div className="rounded-2xl border border-[var(--border-subtle)] bg-[var(--bg-surface)] p-5">
            <h3 className="mb-3 text-sm font-semibold text-[var(--text-primary)]">{t.overview.distribution}</h3>
            {distData.length === 0 ? (
              <div className="py-8 text-center text-xs text-[var(--text-secondary)]">{t.common.noScansYet}</div>
            ) : (
              <div className="h-44">
                <ResponsiveContainer width="100%" height="100%">
                  <PieChart>
                    <Pie data={distData} dataKey="value" nameKey="name" innerRadius={42} outerRadius={68} paddingAngle={3}>
                      {distData.map((entry) => (
                        <Cell key={entry.name} fill={entry.color} />
                      ))}
                    </Pie>
                    <Tooltip
                      contentStyle={{
                        backgroundColor: 'var(--bg-elevated)',
                        borderColor: 'var(--border-subtle)',
                        borderRadius: '10px',
                        fontSize: '12px',
                      }}
                    />
                  </PieChart>
                </ResponsiveContainer>
              </div>
            )}
          </div>

          <div className="rounded-2xl border border-[var(--border-subtle)] bg-[var(--bg-surface)] p-5">
            <h3 className="mb-3 text-sm font-semibold text-[var(--text-primary)]">{t.overview.systemReadiness}</h3>
            <div className="space-y-2.5 text-xs">
              <div className="flex items-center justify-between">
                <span className="flex items-center gap-2 text-[var(--text-secondary)]">
                  <Cpu className="h-3.5 w-3.5 text-[var(--accent-amber)]" />
                  YOLOv8n (640×640)
                </span>
                <span className="font-semibold text-[var(--text-primary)]">
                  {health ? (health.model_loaded ? t.status.real : t.status.mock) : t.status.offline}
                </span>
              </div>
              <div className="flex items-center justify-between">
                <span className="flex items-center gap-2 text-[var(--text-secondary)]">
                  <Database className="h-3.5 w-3.5 text-[var(--accent-teal)]" />
                  Hybrid RAG Index
                </span>
                <span className="font-semibold tabular-nums text-[var(--text-primary)]">
                  {health ? `${health.knowledge_chunks.toLocaleString()} chunks` : '—'}
                </span>
              </div>
              <div className="flex items-center justify-between">
                <span className="flex items-center gap-2 text-[var(--text-secondary)]">
                  <CheckCircle2 className="h-3.5 w-3.5 text-[var(--semantic-success)]" />
                  Chat Turns (Session)
                </span>
                <span className="font-semibold tabular-nums text-[var(--text-primary)]">{messages.length}</span>
              </div>
            </div>
          </div>
        </div>
      </div>
    </div>
  )
}
