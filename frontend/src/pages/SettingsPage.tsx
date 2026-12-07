import React from 'react'
import { Bug, FlaskConical, Moon, RefreshCw, RotateCcw, ShieldCheck, Sliders, Sparkles, Sun, Trash2 } from 'lucide-react'
import { useApp } from '../context/AppContext'
import { tFor } from '../i18n/translations'
import type { AnalysisMode } from '../types/candle'

export const SettingsPage: React.FC = () => {
  const {
    theme,
    setTheme,
    lang,
    setLang,
    analysisMode,
    setAnalysisMode,
    eggScanMode,
    setEggScanMode,
    detectionThreshold,
    setDetectionThreshold,
    resetAnalysisSettings,
    health,
    healthError,
    refreshHealth,
    resetChat,
    clearScans,
    sessionId,
    pushToast,
  } = useApp()
  const t = tFor(lang)

  const modes: Array<{
    id: AnalysisMode
    title: string
    badge?: string
    desc: string
    icon: React.FC<{ className?: string }>
  }> = [
    {
      id: 'flexible',
      title: lang === 'ar' ? 'الوضع المرن' : 'Flexible Mode',
      badge: lang === 'ar' ? 'موصى به' : 'Recommended',
      desc:
        lang === 'ar'
          ? 'يحلل الصور في الإضاءة العادية أو الغرفة المظلمة، مع وجود اليد أو أشياء أخرى أو أكثر من بيضة، ويعرض التوقع المبدئي مع نصائح غير معيقة.'
          : 'Analyzes valid egg photos in bright or dark rooms, with hands, background clutter, off-center eggs, or multiple eggs while keeping honest uncertainty.',
      icon: Sparkles,
    },
    {
      id: 'scientific',
      title: lang === 'ar' ? 'الوضع العلمي' : 'Scientific Mode',
      desc:
        lang === 'ar'
          ? 'يطبق شروط التحقق الصارمة: بوابة الخلفية الداكنة، فحص جودة صارم، ثقة أعلى من 80%، وتوافق الإطارات المتعددة.'
          : 'Applies strict laboratory rules: dark-room gating, strict ROI quality thresholds, >=80% scientific acceptance threshold, and multi-frame stability.',
      icon: FlaskConical,
    },
    {
      id: 'debug',
      title: lang === 'ar' ? 'وضع التصحيح' : 'Debug Mode',
      desc:
        lang === 'ar'
          ? 'يستخدم نفس مرونة التحليل مع فتح التفاصيل التقنية الكاملة تلقائياً (الدرجات الخام، الصناديق، وإصدار الموديل).'
          : 'Uses Flexible capture rules while automatically exposing raw detections, bounding boxes, preprocessing info, latency, and warnings.',
      icon: Bug,
    },
  ]

  return (
    <div className="mx-auto max-w-4xl space-y-6">
      <div>
        <h2 className="text-xl font-bold tracking-tight sm:text-2xl">{t.settings.title}</h2>
        <p className="mt-1 text-sm text-[var(--text-secondary)]">{t.settings.subtitle}</p>
      </div>

      {/* Analysis Mode & Detection Threshold */}
      <div
        data-testid="analysis-mode-section"
        className="rounded-2xl border border-[var(--border-subtle)] bg-[var(--bg-surface)] p-5 space-y-4"
      >
        <div className="flex flex-wrap items-center justify-between gap-2">
          <div className="flex items-center gap-2 text-sm font-semibold">
            <Sliders className="h-4 w-4 text-[var(--accent-amber)]" />
            <span>{lang === 'ar' ? 'وضع التحليل وعتبة الاكتشاف' : 'Analysis Mode & Detection Threshold'}</span>
          </div>
          <button
            type="button"
            data-testid="reset-defaults-btn"
            onClick={() => {
              resetAnalysisSettings()
              pushToast({
                kind: 'info',
                title: lang === 'ar' ? 'تمت استعادة الإعدادات الافتراضية' : 'Analysis settings reset to defaults',
              })
            }}
            className="inline-flex items-center gap-1.5 rounded-xl border border-[var(--border-subtle)] bg-[var(--bg-secondary)] px-3 py-1.5 text-xs font-medium hover:bg-[var(--bg-elevated)]"
          >
            <RotateCcw className="h-3.5 w-3.5" />
            <span>{lang === 'ar' ? 'استعادة الافتراضي' : 'Reset to Defaults'}</span>
          </button>
        </div>

        <div className="grid gap-3 sm:grid-cols-3">
          {modes.map((m) => {
            const Icon = m.icon
            const active = analysisMode === m.id
            return (
              <button
                key={m.id}
                type="button"
                data-testid={`mode-${m.id}`}
                onClick={() => setAnalysisMode(m.id)}
                className={`flex flex-col items-start rounded-xl border p-3.5 text-start transition ${
                  active
                    ? 'border-[var(--accent-amber)] bg-[var(--accent-amber)]/12'
                    : 'border-[var(--border-subtle)] bg-[var(--bg-secondary)] hover:bg-[var(--bg-elevated)]'
                }`}
              >
                <div className="flex w-full items-center justify-between gap-2">
                  <span className="inline-flex items-center gap-1.5 text-xs font-semibold text-[var(--text-primary)]">
                    <Icon className={`h-3.5 w-3.5 ${active ? 'text-[var(--accent-amber)]' : 'text-[var(--text-secondary)]'}`} />
                    {m.title}
                  </span>
                  {m.badge && (
                    <span className="rounded-full bg-[var(--accent-teal)]/20 px-2 py-0.5 text-[10px] font-semibold text-[var(--accent-teal)]">
                      {m.badge}
                    </span>
                  )}
                </div>
                <p className="mt-1.5 text-[11px] leading-relaxed text-[var(--text-secondary)]">{m.desc}</p>
              </button>
            )
          })}
        </div>

        <div className="grid gap-3 sm:grid-cols-2">
          <button
            type="button"
            data-testid="egg-mode-single"
            onClick={() => setEggScanMode('single')}
            className={`rounded-xl border p-3.5 text-start transition ${
              eggScanMode === 'single'
                ? 'border-[var(--accent-teal)] bg-[var(--accent-teal)]/12'
                : 'border-[var(--border-subtle)] bg-[var(--bg-secondary)] hover:bg-[var(--bg-elevated)]'
            }`}
          >
            <div className="flex items-center justify-between text-xs font-semibold text-[var(--text-primary)]">
              <span>{lang === 'ar' ? 'وضع البيضة الواحدة (الافتراضي)' : 'Single Egg Mode (Default)'}</span>
              {eggScanMode === 'single' && (
                <span className="rounded-full bg-[var(--accent-teal)]/20 px-2 py-0.5 text-[10px] text-[var(--accent-teal)]">Active</span>
              )}
            </div>
            <p className="mt-1 text-[11px] text-[var(--text-secondary)]">
              {lang === 'ar'
                ? 'يعرض أعلى اكتشاف مؤهل كثقة رئيسية لتجنب تشتيت اليد أو العناصر الجانبية، مع حفظ باقي المرشحين في التفاصيل التقنية.'
                : 'Prioritizes the top qualifying detection while preserving any secondary candidates in Technical Details.'}
            </p>
          </button>
          <button
            type="button"
            data-testid="egg-mode-multiple"
            onClick={() => setEggScanMode('multiple')}
            className={`rounded-xl border p-3.5 text-start transition ${
              eggScanMode === 'multiple'
                ? 'border-[var(--accent-teal)] bg-[var(--accent-teal)]/12'
                : 'border-[var(--border-subtle)] bg-[var(--bg-secondary)] hover:bg-[var(--bg-elevated)]'
            }`}
          >
            <div className="flex items-center justify-between text-xs font-semibold text-[var(--text-primary)]">
              <span>{lang === 'ar' ? 'وضع البيض المتعدد' : 'Multiple Eggs Mode'}</span>
              {eggScanMode === 'multiple' && (
                <span className="rounded-full bg-[var(--accent-teal)]/20 px-2 py-0.5 text-[10px] text-[var(--accent-teal)]">Active</span>
              )}
            </div>
            <p className="mt-1 text-[11px] text-[var(--text-secondary)]">
              {lang === 'ar'
                ? 'يعرض كل البيض المكتشف في أطباق أو كراتين البيض مع صندوق تحديد وتوقع لكل بيضة.'
                : 'Displays all qualifying egg detections (e.g. trays or cartons) with individual boxes, labels, and confidence scores.'}
            </p>
          </button>
        </div>

        <div className="rounded-xl border border-[var(--border-subtle)] bg-[var(--bg-secondary)] p-4 space-y-2">
          <div className="flex items-center justify-between text-xs">
            <span className="font-semibold text-[var(--text-primary)]">
              {lang === 'ar' ? 'عتبة اكتشاف البيضة (Detection Threshold)' : 'Detection Confidence Threshold'}
            </span>
            <span data-testid="threshold-value" className="font-mono-tech font-bold text-[var(--accent-teal)]">
              {Math.round(detectionThreshold * 100)}% ({detectionThreshold.toFixed(2)})
            </span>
          </div>
          <input
            data-testid="threshold-slider"
            type="range"
            min={0.05}
            max={0.85}
            step={0.05}
            value={detectionThreshold}
            onChange={(e) => setDetectionThreshold(Number(e.target.value))}
            className="w-full accent-[var(--accent-amber)]"
          />
          <p className="text-[11px] leading-relaxed text-[var(--text-secondary)]">
            {lang === 'ar'
              ? 'الافتراضي التجريبي للوضع المرن هو 50% (0.50) لتقليل الاكتشافات الخاطئة للأصابع أو الهواتف مع الحفاظ على المرونة. تقليل العتبة يزيد احتمالية الاكتشافات الخاطئة، ورفعها قد يفوّت بعض البيض. تغيير العتبة لا يغير الدقة العلمية.'
              : 'Experimental Flexible Mode default is 50% (0.50) to curb false positives on fingers or smartphones while staying unconstrained. Lowering catches weaker eggs at higher false-positive risk; raising reduces false positives at risk of missed eggs.'}
          </p>
        </div>
      </div>

      {/* Appearance & Language */}
      <div className="rounded-2xl border border-[var(--border-subtle)] bg-[var(--bg-surface)] p-5 space-y-4">
        <h3 className="text-sm font-semibold">{t.settings.appearance}</h3>
        <div className="grid gap-4 sm:grid-cols-2">
          <div>
            <div className="mb-2 text-xs text-[var(--text-secondary)]">{t.settings.themeLabel}</div>
            <div className="flex gap-2">
              <button
                type="button"
                onClick={() => setTheme('dark')}
                className={`inline-flex flex-1 items-center justify-center gap-2 rounded-xl border px-3 py-2.5 text-xs font-medium ${
                  theme === 'dark'
                    ? 'border-[var(--accent-amber)] bg-[var(--accent-amber)]/15 text-[var(--accent-amber)]'
                    : 'border-[var(--border-subtle)] bg-[var(--bg-secondary)]'
                }`}
              >
                <Moon className="h-3.5 w-3.5" />
                {t.settings.dark}
              </button>
              <button
                type="button"
                onClick={() => setTheme('light')}
                className={`inline-flex flex-1 items-center justify-center gap-2 rounded-xl border px-3 py-2.5 text-xs font-medium ${
                  theme === 'light'
                    ? 'border-[var(--accent-amber)] bg-[var(--accent-amber)]/15 text-[var(--accent-amber)]'
                    : 'border-[var(--border-subtle)] bg-[var(--bg-secondary)]'
                }`}
              >
                <Sun className="h-3.5 w-3.5" />
                {t.settings.light}
              </button>
            </div>
          </div>

          <div>
            <div className="mb-2 text-xs text-[var(--text-secondary)]">{t.settings.languageLabel}</div>
            <div className="flex gap-2">
              <button
                type="button"
                onClick={() => setLang('en')}
                className={`flex-1 rounded-xl border px-3 py-2.5 text-xs font-medium ${
                  lang === 'en'
                    ? 'border-[var(--accent-teal)] bg-[var(--accent-teal)]/15 text-[var(--accent-teal)]'
                    : 'border-[var(--border-subtle)] bg-[var(--bg-secondary)]'
                }`}
              >
                English (LTR)
              </button>
              <button
                type="button"
                onClick={() => setLang('ar')}
                className={`flex-1 rounded-xl border px-3 py-2.5 text-xs font-medium ${
                  lang === 'ar'
                    ? 'border-[var(--accent-teal)] bg-[var(--accent-teal)]/15 text-[var(--accent-teal)]'
                    : 'border-[var(--border-subtle)] bg-[var(--bg-secondary)]'
                }`}
              >
                العربية (RTL)
              </button>
            </div>
          </div>
        </div>
      </div>

      {/* Session Actions */}
      <div className="rounded-2xl border border-[var(--border-subtle)] bg-[var(--bg-surface)] p-5 space-y-4">
        <div className="flex items-center justify-between">
          <h3 className="text-sm font-semibold">{t.settings.sessionActions}</h3>
          <span className="font-mono-tech text-[11px] text-[var(--text-secondary)]">{sessionId}</span>
        </div>
        <div className="flex flex-wrap gap-3">
          <button
            type="button"
            onClick={() => void resetChat()}
            className="inline-flex items-center gap-2 rounded-xl border border-[var(--border-subtle)] bg-[var(--bg-secondary)] px-4 py-2 text-xs font-medium hover:bg-[var(--bg-elevated)]"
          >
            <RefreshCw className="h-3.5 w-3.5" />
            {t.settings.resetChatBtn}
          </button>
          <button
            type="button"
            onClick={() => {
              clearScans()
              void resetChat()
              pushToast({ kind: 'info', title: t.settings.resetAllBtn })
            }}
            className="inline-flex items-center gap-2 rounded-xl border border-[var(--semantic-error)]/40 bg-[var(--semantic-error)]/10 px-4 py-2 text-xs font-semibold text-[var(--semantic-error)]"
          >
            <Trash2 className="h-3.5 w-3.5" />
            {t.settings.resetAllBtn}
          </button>
        </div>
      </div>

      {/* System Diagnostics */}
      <div className="rounded-2xl border border-[var(--border-subtle)] bg-[var(--bg-surface)] p-5 space-y-3">
        <div className="flex items-center justify-between">
          <div className="flex items-center gap-2 text-sm font-semibold">
            <ShieldCheck className="h-4 w-4 text-[var(--semantic-success)]" />
            <span>{t.settings.diagnostics}</span>
          </div>
          <button
            type="button"
            onClick={() => void refreshHealth()}
            className="inline-flex items-center gap-1.5 rounded-xl border border-[var(--border-subtle)] px-3 py-1.5 text-xs hover:bg-[var(--bg-elevated)]"
          >
            <RefreshCw className="h-3.5 w-3.5" />
            Refresh
          </button>
        </div>

        <pre className="overflow-x-auto rounded-xl bg-[var(--bg-secondary)] p-3 font-mono-tech text-xs">
          {JSON.stringify(health ?? { status: 'offline', error: healthError }, null, 2)}
        </pre>
        <p className="text-xs text-[var(--text-secondary)]">{t.settings.envNote}</p>
      </div>
    </div>
  )
}
