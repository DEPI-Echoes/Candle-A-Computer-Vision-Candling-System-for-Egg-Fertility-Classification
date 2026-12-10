import React, { useMemo, useState } from 'react'
import { Bot, GitCompare, Search, Trash2 } from 'lucide-react'
import { useApp } from '../context/AppContext'
import { tFor } from '../i18n/translations'
import type { ScanRecord } from '../types/candle'
import { decisionBadgeInfo } from '../utils/decisionUi'

export const HistoryPage: React.FC = () => {
  const { lang, scans, setActiveScanId, setWorkspace, clearScans, pushToast } = useApp()
  const t = tFor(lang)

  const [query, setQuery] = useState('')
  const [predFilter, setPredFilter] = useState<'all' | 'Fertile' | 'Infertile' | 'none'>('all')
  const [modeFilter, setModeFilter] = useState<'all' | 'real' | 'mock'>('all')
  const [minConf, setMinConf] = useState(0)
  const [confirmClear, setConfirmClear] = useState(false)
  const [compareA, setCompareA] = useState<string>(scans[0]?.scan_id ?? '')
  const [compareB, setCompareB] = useState<string>(scans[1]?.scan_id ?? '')
  const [detailScan, setDetailScan] = useState<ScanRecord | null>(null)

  const filtered = useMemo(() => {
    const q = query.trim().toLowerCase()
    return scans.filter((s) => {
      if (q && !`${s.scan_id} ${s.file_name} ${s.prediction ?? ''}`.toLowerCase().includes(q)) return false
      if (predFilter === 'Fertile' && s.prediction !== 'Fertile') return false
      if (predFilter === 'Infertile' && s.prediction !== 'Infertile') return false
      if (predFilter === 'none' && s.detected) return false
      if (modeFilter === 'real' && s.mock) return false
      if (modeFilter === 'mock' && !s.mock) return false
      if (minConf > 0 && (s.confidence ?? 0) * 100 < minConf) return false
      return true
    })
  }, [scans, query, predFilter, modeFilter, minConf])

  const scanA = scans.find((s) => s.scan_id === compareA) ?? scans[0] ?? null
  const scanB = scans.find((s) => s.scan_id === compareB) ?? scans[1] ?? null

  return (
    <div className="space-y-6">
      <div className="flex flex-wrap items-end justify-between gap-4">
        <div>
          <h2 className="text-xl font-bold tracking-tight sm:text-2xl">{t.history.title}</h2>
          <p className="mt-1 text-sm text-[var(--text-secondary)]">{t.history.subtitle}</p>
          <p className="mt-1 text-xs text-[var(--accent-teal)]">{t.common.sessionScopeNote}</p>
        </div>
        {scans.length > 0 && (
          <button
            type="button"
            onClick={() => {
              if (!confirmClear) {
                setConfirmClear(true)
                window.setTimeout(() => setConfirmClear(false), 3000)
                return
              }
              clearScans()
              setConfirmClear(false)
              pushToast({ kind: 'info', title: t.history.clearHistory })
            }}
            className="inline-flex items-center gap-1.5 rounded-xl border border-[var(--semantic-error)]/40 bg-[var(--semantic-error)]/10 px-3.5 py-2 text-xs font-semibold text-[var(--semantic-error)]"
          >
            <Trash2 className="h-3.5 w-3.5" />
            {confirmClear ? t.history.confirmClear : t.history.clearHistory}
          </button>
        )}
      </div>

      {/* Filters */}
      <div className="grid gap-3 rounded-2xl border border-[var(--border-subtle)] bg-[var(--bg-surface)] p-4 sm:grid-cols-2 lg:grid-cols-4">
        <div className="flex items-center gap-2 rounded-xl border border-[var(--border-subtle)] bg-[var(--bg-secondary)] px-3 py-2">
          <Search className="h-4 w-4 text-[var(--text-secondary)]" />
          <input
            type="text"
            value={query}
            onChange={(e) => setQuery(e.target.value)}
            placeholder={t.history.searchPlaceholder}
            className="w-full bg-transparent text-xs focus:outline-none"
          />
        </div>
        <select
          value={predFilter}
          onChange={(e) => setPredFilter(e.target.value as any)}
          className="rounded-xl border border-[var(--border-subtle)] bg-[var(--bg-secondary)] px-3 py-2 text-xs"
        >
          <option value="all">{t.history.allPredictions}</option>
          <option value="Fertile">Fertile</option>
          <option value="Infertile">Infertile</option>
          <option value="none">{t.scan.noEggDetected}</option>
        </select>
        <select
          value={modeFilter}
          onChange={(e) => setModeFilter(e.target.value as any)}
          className="rounded-xl border border-[var(--border-subtle)] bg-[var(--bg-secondary)] px-3 py-2 text-xs"
        >
          <option value="all">{t.history.allModes}</option>
          <option value="real">{t.common.realMode}</option>
          <option value="mock">{t.common.mockMode}</option>
        </select>
        <div className="flex items-center gap-3 px-1 text-xs">
          <span className="shrink-0 text-[var(--text-secondary)]">Min Conf: {minConf}%</span>
          <input
            type="range"
            min={0}
            max={95}
            step={5}
            value={minConf}
            onChange={(e) => setMinConf(Number(e.target.value))}
            className="w-full accent-[var(--accent-amber)]"
          />
        </div>
      </div>

      {/* History List */}
      {filtered.length === 0 ? (
        <div className="rounded-2xl border border-dashed border-[var(--border-subtle)] bg-[var(--bg-surface)] p-12 text-center text-sm text-[var(--text-secondary)]">
          {t.common.noScansYet}
        </div>
      ) : (
        <div className="grid gap-4 sm:grid-cols-2 lg:grid-cols-3">
          {filtered.map((s) => (
            <div
              key={s.scan_id}
              className="flex flex-col justify-between rounded-2xl border border-[var(--border-subtle)] bg-[var(--bg-surface)] p-4"
            >
              <div>
                <div className="relative overflow-hidden rounded-xl bg-black">
                  <img
                    src={`data:image/jpeg;base64,${s.annotated_image_b64}`}
                    alt={s.file_name}
                    onClick={() => setDetailScan(s)}
                    className="h-44 w-full cursor-pointer object-contain"
                  />
                </div>
                <div className="mt-3 flex items-center justify-between gap-2">
                  <span className={`rounded-full px-2.5 py-0.5 text-[11px] font-semibold ${decisionBadgeInfo(s.decision_status, lang).cls}`}>
                    {decisionBadgeInfo(s.decision_status, lang).label}
                  </span>
                  <span className="text-sm font-bold tabular-nums">
                    {s.confidence != null ? `${Math.round(s.confidence * 100)}%` : '—'}
                  </span>
                </div>
                <div dir="ltr" className="mt-1.5 truncate font-mono-tech text-[11px] text-[var(--text-secondary)]">
                  {s.scan_id} • {s.analysis_mode || 'flexible'} • {s.prediction ?? 'no egg'}
                  {s.detection_confidence != null ? ` • det ${Math.round(s.detection_confidence * 100)}%` : ''}
                  {' • '}
                  {s.mock ? t.common.mockMode : t.common.realMode}
                </div>
              </div>

              <button
                type="button"
                onClick={() => {
                  setActiveScanId(s.scan_id)
                  setWorkspace('assistant')
                }}
                className="mt-3 inline-flex w-full items-center justify-center gap-1.5 rounded-xl border border-[var(--border-subtle)] bg-[var(--bg-secondary)] py-2 text-xs font-medium hover:bg-[var(--bg-elevated)]"
              >
                <Bot className="h-3.5 w-3.5 text-[var(--accent-teal)]" />
                {t.history.reopenAssistant}
              </button>
            </div>
          ))}
        </div>
      )}

      {/* Side-by-Side Comparison */}
      {scans.length >= 2 && scanA && scanB && (
        <div className="rounded-2xl border border-[var(--border-subtle)] bg-[var(--bg-surface)] p-5">
          <div className="mb-4 flex items-center gap-2 text-sm font-semibold">
            <GitCompare className="h-4 w-4 text-[var(--accent-amber)]" />
            <span>{t.history.compareTitle}</span>
          </div>
          <div className="grid gap-4 md:grid-cols-2">
            {[
              { label: t.history.selectA, val: scanA.scan_id, set: setCompareA, item: scanA },
              { label: t.history.selectB, val: scanB.scan_id, set: setCompareB, item: scanB },
            ].map((slot) => (
              <div key={slot.label} className="space-y-3 rounded-xl border border-[var(--border-subtle)] bg-[var(--bg-secondary)] p-4">
                <select
                  value={slot.val}
                  onChange={(e) => slot.set(e.target.value)}
                  className="w-full rounded-lg border border-[var(--border-subtle)] bg-[var(--bg-surface)] px-3 py-1.5 text-xs"
                >
                  {scans.map((s) => (
                    <option key={s.scan_id} value={s.scan_id}>
                      {s.scan_id} — {s.detected ? `${s.prediction} (${Math.round((s.confidence ?? 0) * 100)}%)` : 'No egg'}
                    </option>
                  ))}
                </select>
                <img
                  src={`data:image/jpeg;base64,${slot.item.annotated_image_b64}`}
                  alt={slot.item.file_name}
                  className="h-44 w-full rounded-lg bg-black object-contain"
                />
                <div className="grid grid-cols-3 gap-2 text-xs">
                  <div>
                    <div className="text-[var(--text-secondary)]">Decision</div>
                    <div className="font-semibold">{decisionBadgeInfo(slot.item.decision_status, lang).label}</div>
                  </div>
                  <div>
                    <div className="text-[var(--text-secondary)]">{t.common.confidence}</div>
                    <div className="font-semibold tabular-nums">
                      {slot.item.confidence != null ? `${(slot.item.confidence * 100).toFixed(1)}%` : '—'}
                    </div>
                  </div>
                  <div>
                    <div className="text-[var(--text-secondary)]">Raw / Quality</div>
                    <div className="font-semibold capitalize">
                      {slot.item.raw_class_id ?? '—'} / {slot.item.image_quality_status || '—'}
                    </div>
                  </div>
                </div>
              </div>
            ))}
          </div>
        </div>
      )}

      {/* Detail Modal */}
      {detailScan && (
        <div
          onClick={() => setDetailScan(null)}
          className="fixed inset-0 z-50 flex items-center justify-center bg-black/75 p-4"
        >
          <div
            onClick={(e) => e.stopPropagation()}
            className="max-h-[90vh] w-full max-w-xl overflow-y-auto rounded-2xl border border-[var(--border-subtle)] bg-[var(--bg-surface)] p-5"
          >
            <img
              src={`data:image/jpeg;base64,${detailScan.annotated_image_b64}`}
              alt={detailScan.file_name}
              className="max-h-72 w-full rounded-xl bg-black object-contain"
            />
            <pre className="mt-4 overflow-x-auto rounded-xl bg-[var(--bg-secondary)] p-3 font-mono-tech text-[11px]">
              {JSON.stringify(
                { ...detailScan, annotated_image_b64: undefined, original_image_b64: undefined },
                null,
                2,
              )}
            </pre>
          </div>
        </div>
      )}
    </div>
  )
}
