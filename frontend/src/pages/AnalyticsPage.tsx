import React, { useMemo } from 'react'
import {
  Bar,
  BarChart,
  CartesianGrid,
  Cell,
  Pie,
  PieChart,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from 'recharts'
import { useApp } from '../context/AppContext'
import { tFor } from '../i18n/translations'
import { isAcceptedFertile, isAcceptedInfertile } from '../utils/decisionUi'

export const AnalyticsPage: React.FC = () => {
  const { lang, scans } = useApp()
  const t = tFor(lang)

  const summary = useMemo(() => {
    const totalScans = scans.length
    const totalDetectedEggs = scans.reduce(
      (sum, s) => sum + (s.detected_count ?? (s.detections?.length || (s.detected ? 1 : 0))),
      0,
    )
    const provisionalFertile = scans.filter((s) => s.detected && s.prediction === 'Fertile').length
    const provisionalInfertile = scans.filter((s) => s.detected && s.prediction === 'Infertile').length
    const scientificallyAccepted = scans.filter((s) => isAcceptedFertile(s) || isAcceptedInfertile(s)).length
    const noDetections = scans.filter((s) => !s.detected).length

    const highConf = scans.filter((s) => s.detected && (s.confidence ?? 0) >= 0.8).length
    const moderateConf = scans.filter((s) => s.detected && (s.confidence ?? 0) >= 0.5 && (s.confidence ?? 0) < 0.8).length
    const lowConf = scans.filter((s) => s.detected && (s.confidence ?? 0) < 0.5).length

    const predictionDist = [
      { name: 'Provisional Fertile', value: provisionalFertile, color: '#34D399' },
      { name: 'Provisional Infertile', value: provisionalInfertile, color: '#FFB65C' },
      { name: 'No Detection', value: noDetections, color: '#64748B' },
    ]
    const bandDist = [
      { band: 'High (≥80%)', count: highConf },
      { band: 'Moderate (50–79%)', count: moderateConf },
      { band: 'Low (<50%)', count: lowConf },
      { band: 'No Detection', count: noDetections },
    ]
    const decisionDist = [
      { name: 'Sci. Accepted', count: scientificallyAccepted },
      { name: 'Provisional (Unverified)', count: scans.filter((s) => s.detected && !s.scientifically_verified).length },
      { name: 'No Detection', count: noDetections },
    ]
    const qualityDist = [
      { name: 'Good', count: scans.filter((s) => s.image_quality_status === 'good').length },
      { name: 'Warning (Advisory)', count: scans.filter((s) => s.image_quality_status === 'warning').length },
      { name: 'Poor', count: scans.filter((s) => s.image_quality_status === 'poor').length },
    ]
    return {
      totalScans,
      totalDetectedEggs,
      provisionalFertile,
      provisionalInfertile,
      scientificallyAccepted,
      noDetections,
      highConf,
      moderateConf,
      lowConf,
      predictionDist,
      bandDist,
      decisionDist,
      qualityDist,
    }
  }, [scans])

  return (
    <div className="space-y-6">
      <div>
        <h2 className="text-xl font-bold tracking-tight sm:text-2xl">{t.analytics.title}</h2>
        <p className="mt-1 text-sm text-[var(--text-secondary)]">{t.analytics.subtitle}</p>
        <p className="mt-1 text-xs text-[var(--semantic-warning)]">
          {t.analytics.disclaimer} Provisional model predictions are shown separately from scientifically verified decisions.
        </p>
      </div>

      {/* Distinct KPI Breakdown */}
      <div className="grid grid-cols-2 gap-3 sm:grid-cols-3 lg:grid-cols-6">
        {[
          { label: 'Total Scans', value: summary.totalScans },
          { label: 'Detected Eggs', value: summary.totalDetectedEggs },
          { label: 'Provisional Fertile', value: summary.provisionalFertile },
          { label: 'Provisional Infertile', value: summary.provisionalInfertile },
          { label: 'Sci. Accepted', value: summary.scientificallyAccepted },
          { label: 'No Detections', value: summary.noDetections },
        ].map((item) => (
          <div key={item.label} className="rounded-xl border border-[var(--border-subtle)] bg-[var(--bg-surface)] p-3.5 text-xs">
            <div className="text-[var(--text-secondary)]">{item.label}</div>
            <div className="mt-1 text-xl font-bold tabular-nums text-[var(--text-primary)]">{item.value}</div>
          </div>
        ))}
      </div>

      {scans.length === 0 ? (
        <div className="rounded-2xl border border-dashed border-[var(--border-subtle)] bg-[var(--bg-surface)] p-12 text-center text-sm text-[var(--text-secondary)]">
          {t.common.noScansYet}
        </div>
      ) : (
        <div className="grid gap-6 lg:grid-cols-2">
          <div className="rounded-2xl border border-[var(--border-subtle)] bg-[var(--bg-surface)] p-5">
            <h3 className="mb-4 text-sm font-semibold">Provisional Model Predictions</h3>
            <div className="h-60">
              <ResponsiveContainer width="100%" height="100%">
                <PieChart>
                  <Pie
                    data={summary.predictionDist.filter((d) => d.value > 0)}
                    dataKey="value"
                    nameKey="name"
                    innerRadius={50}
                    outerRadius={84}
                    label
                  >
                    {summary.predictionDist
                      .filter((d) => d.value > 0)
                      .map((entry) => (
                        <Cell key={entry.name} fill={entry.color} />
                      ))}
                  </Pie>
                  <Tooltip />
                </PieChart>
              </ResponsiveContainer>
            </div>
          </div>

          <div className="rounded-2xl border border-[var(--border-subtle)] bg-[var(--bg-surface)] p-5">
            <h3 className="mb-4 text-sm font-semibold">Confidence Bands (High / Moderate / Low)</h3>
            <div className="h-60">
              <ResponsiveContainer width="100%" height="100%">
                <BarChart data={summary.bandDist}>
                  <CartesianGrid strokeDasharray="3 3" stroke="var(--border-subtle)" />
                  <XAxis dataKey="band" stroke="var(--text-secondary)" fontSize={11} />
                  <YAxis allowDecimals={false} stroke="var(--text-secondary)" fontSize={12} />
                  <Tooltip />
                  <Bar dataKey="count" fill="#2DD4BF" radius={[6, 6, 0, 0]} />
                </BarChart>
              </ResponsiveContainer>
            </div>
          </div>

          <div className="rounded-2xl border border-[var(--border-subtle)] bg-[var(--bg-surface)] p-5">
            <h3 className="mb-4 text-sm font-semibold">Provisional vs. Scientifically Accepted</h3>
            <div className="h-60">
              <ResponsiveContainer width="100%" height="100%">
                <BarChart data={summary.decisionDist}>
                  <CartesianGrid strokeDasharray="3 3" stroke="var(--border-subtle)" />
                  <XAxis dataKey="name" stroke="var(--text-secondary)" fontSize={11} />
                  <YAxis allowDecimals={false} stroke="var(--text-secondary)" fontSize={12} />
                  <Tooltip />
                  <Bar dataKey="count" fill="#60A5FA" radius={[6, 6, 0, 0]} />
                </BarChart>
              </ResponsiveContainer>
            </div>
          </div>

          <div className="rounded-2xl border border-[var(--border-subtle)] bg-[var(--bg-surface)] p-5">
            <h3 className="mb-4 text-sm font-semibold">{t.analytics.qualityTitle}</h3>
            <div className="h-60">
              <ResponsiveContainer width="100%" height="100%">
                <BarChart data={summary.qualityDist}>
                  <CartesianGrid strokeDasharray="3 3" stroke="var(--border-subtle)" />
                  <XAxis dataKey="name" stroke="var(--text-secondary)" fontSize={12} />
                  <YAxis allowDecimals={false} stroke="var(--text-secondary)" fontSize={12} />
                  <Tooltip />
                  <Bar dataKey="count" fill="#FFB65C" radius={[6, 6, 0, 0]} />
                </BarChart>
              </ResponsiveContainer>
            </div>
          </div>
        </div>
      )}
    </div>
  )
}
