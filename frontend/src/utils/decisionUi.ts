import type { Language, PredictResponse } from '../types/candle'

export function isAcceptedFertile(s: Pick<PredictResponse, 'decision_status' | 'decision_accepted'>): boolean {
  return Boolean(s.decision_accepted && s.decision_status === 'fertile_prediction')
}

export function isAcceptedInfertile(s: Pick<PredictResponse, 'decision_status' | 'decision_accepted'>): boolean {
  return Boolean(s.decision_accepted && s.decision_status === 'infertile_prediction')
}

export function decisionBadgeInfo(status: string | null | undefined, lang: Language) {
  switch (status) {
    case 'fertile_prediction':
      return {
        label: lang === 'ar' ? 'توقع مقبول: مخصبة' : 'Accepted: Fertile',
        cls: 'bg-[var(--semantic-success)]/20 text-[var(--semantic-success)] ring-1 ring-[var(--semantic-success)]/40',
        ringColor: 'var(--semantic-success)',
      }
    case 'infertile_prediction':
      return {
        label: lang === 'ar' ? 'توقع مقبول: غير مخصبة' : 'Accepted: Infertile',
        cls: 'bg-[var(--accent-amber)]/20 text-[var(--accent-amber)] ring-1 ring-[var(--accent-amber)]/40',
        ringColor: 'var(--accent-amber)',
      }
    case 'poor_image_quality':
      return {
        label: lang === 'ar' ? 'جودة صورة غير صالحة' : 'Poor Image Quality',
        cls: 'bg-[var(--semantic-error)]/20 text-[var(--semantic-error)] ring-1 ring-[var(--semantic-error)]/40',
        ringColor: 'var(--semantic-error)',
      }
    case 'unsupported_conditions':
      return {
        label: lang === 'ar' ? 'ظروف خارج النطاق الموثّق' : 'Unsupported Conditions',
        cls: 'bg-[var(--semantic-error)]/20 text-[var(--semantic-error)] ring-1 ring-[var(--semantic-error)]/40',
        ringColor: 'var(--semantic-error)',
      }
    case 'unverified_mapping':
      return {
        label: lang === 'ar' ? 'تعيين الكلاسات غير موثّق' : 'Unverified Class Mapping',
        cls: 'bg-[var(--semantic-warning)]/20 text-[var(--semantic-warning)] ring-1 ring-[var(--semantic-warning)]/40',
        ringColor: 'var(--semantic-warning)',
      }
    case 'no_egg_detected':
      return {
        label: lang === 'ar' ? 'لم يتم اكتشاف بيضة' : 'No Egg Detected',
        cls: 'bg-slate-600/25 text-slate-300 ring-1 ring-slate-500/40',
        ringColor: '#64748B',
      }
    case 'classification_unavailable':
      return {
        label: lang === 'ar' ? 'التصنيف غير متاح' : 'Classification Unavailable',
        cls: 'bg-[var(--semantic-error)]/20 text-[var(--semantic-error)] ring-1 ring-[var(--semantic-error)]/40',
        ringColor: 'var(--semantic-error)',
      }
    default:
      return {
        label: lang === 'ar' ? 'النتيجة غير حاسمة' : 'Inconclusive',
        cls: 'bg-[var(--semantic-warning)]/20 text-[var(--semantic-warning)] ring-1 ring-[var(--semantic-warning)]/40',
        ringColor: 'var(--semantic-warning)',
      }
  }
}

const WARNING_LABELS: Record<string, { en: string; ar: string }> = {
  mock_mode_active: {
    en: 'Demo / mock mode active (not real model weights)',
    ar: 'الوضع التجريبي مفعل (نتيجة محاكاة وليست من الموديل الحقيقي)',
  },
  poor_image_quality: {
    en: 'Poor image quality — retake in a dark room',
    ar: 'جودة الصورة غير كافية — أعد التصوير في غرفة مظلمة',
  },
  image_quality_warnings: {
    en: 'Lighting or framing needs adjustment',
    ar: 'الإضاءة أو زاوية التصوير تحتاج تعديل',
  },
  unsupported_table_egg: {
    en: 'Commercial table eggs are outside validated hatching conditions',
    ar: 'بيض المائدة التجاري خارج نطاق ظروف التفريخ الموثّقة',
  },
  unsupported_not_incubated: {
    en: 'Egg marked as not incubated (no embryo structures expected yet)',
    ar: 'البيضة غير محضّنة (لا تتكون علامات جنين قبل التحضين)',
  },
  unsupported_refrigerated_storage: {
    en: 'Refrigerated storage is outside normal incubation conditions',
    ar: 'حفظ البيضة في التلاجة خارج ظروف التحضين المعتمدة',
  },
  early_incubation_day_below_5: {
    en: 'Before day 5 of incubation, fertile eggs often look clear',
    ar: 'قبل اليوم الخامس من التحضين قد يبدو البيض المخصب صافياً',
  },
  unknown_incubation_stage: {
    en: 'Incubation stage and egg source unknown',
    ar: 'مرحلة التحضين ومصدر البيضة غير معروفين',
  },
  multiframe_unstable: {
    en: 'Predictions varied across frames',
    ar: 'النتائج اختلفت بين الإطارات المتتالية',
  },
  unverified_class_mapping: {
    en: 'Provisional label assignment (awaiting poultry-expert check)',
    ar: 'تسمية التصنيف مبدئية وبانتظار تأكيد خبير دواجن',
  },
  classification_unavailable: {
    en: 'Egg detected, but EfficientNet-B0 fertility classification is unavailable',
    ar: 'تم كشف البيضة، لكن تصنيف الخصوبة بـ EfficientNet-B0 غير متاح حالياً',
  },
  low_resolution: {
    en: 'Image resolution is too low',
    ar: 'دقة الصورة منخفضة',
  },
  severely_underexposed: {
    en: 'Image is too dark',
    ar: 'الصورة مظلمة أكثر من اللازم',
  },
  bright_background: {
    en: 'Background light is too bright',
    ar: 'إضاءة الخلفية أو الغرفة عالية جداً',
  },
  overexposed_glare: {
    en: 'Surface glare or overexposure detected',
    ar: 'يوجد وهج أو سطوع زائد على الصورة',
  },
  blurry: {
    en: 'Camera focus is blurry',
    ar: 'الصورة مهزوزة أو غير واضحة',
  },
  low_contrast: {
    en: 'Low image contrast',
    ar: 'التباين في الصورة منخفض',
  },
  roi_overexposed: {
    en: 'Egg area is overexposed',
    ar: 'منطقة البيضة شديدة السطوع',
  },
  roi_saturated: {
    en: 'Bright white-out saturation inside egg region',
    ar: 'إضاءة مشبعة جداً تخفي التفاصيل داخل البيضة',
  },
  roi_underexposed: {
    en: 'Light passing through the egg is too weak',
    ar: 'الضوء المار عبر البيضة ضعيف جداً',
  },
  roi_low_contrast: {
    en: 'Low contrast inside the egg region',
    ar: 'التباين داخل منطقة البيضة ضعيف',
  },
  roi_blurry: {
    en: 'Egg region is out of focus',
    ar: 'منطقة البيضة نفسها غير واضحة التركيز',
  },
  egg_too_small: {
    en: 'Egg appears too small — move closer',
    ar: 'البيضة صغيرة في الإطار — قرّب الكاميرا',
  },
  partial_visibility: {
    en: 'Part of the egg is clipped at the edge',
    ar: 'جزء من البيضة مقصوص عند الحافة',
  },
  background_interference: {
    en: 'Bright clutter or light leak around the egg',
    ar: 'تداخل ضوئي في الخلفية حول البيضة',
  },
}

export function translateWarningCode(code: string, lang: Language): string {
  const clean = String(code || '').replace(/^quality:/, '').trim()
  const entry = WARNING_LABELS[clean]
  if (entry) return entry[lang]
  const lowConf = clean.match(/^low_decision_confidence_below_(\d+)$/)
  if (lowConf) {
    const thr = lowConf[1]
    return lang === 'ar'
      ? `نسبة الثقة أقل من حد الاعتماد (${thr}%)`
      : `Confidence is below the ${thr}% acceptance threshold`
  }
  return clean.replace(/_/g, ' ')
}

export function formatPctClean(value: number | null | undefined): string {
  if (value == null || Number.isNaN(value)) return '—'
  const pct = Math.round(value * 1000) / 10
  return Math.abs(pct - Math.round(pct)) < 0.05 ? `${Math.round(pct)}%` : `${pct.toFixed(1)}%`
}

export function confidenceBadgeInfo(level: string | null | undefined, lang: Language) {
  switch (level) {
    case 'high':
      return {
        label: lang === 'ar' ? 'ثقة عالية' : 'High confidence',
        cls: 'bg-[var(--semantic-success)]/20 text-[var(--semantic-success)] ring-1 ring-[var(--semantic-success)]/40',
      }
    case 'moderate':
      return {
        label: lang === 'ar' ? 'ثقة متوسطة' : 'Moderate confidence',
        cls: 'bg-[var(--accent-amber)]/20 text-[var(--accent-amber)] ring-1 ring-[var(--accent-amber)]/40',
      }
    case 'low':
      return {
        label: lang === 'ar' ? 'ثقة منخفضة' : 'Low confidence',
        cls: 'bg-[var(--semantic-warning)]/20 text-[var(--semantic-warning)] ring-1 ring-[var(--semantic-warning)]/40',
      }
    default:
      return {
        label: lang === 'ar' ? 'لا يوجد اكتشاف مؤهل' : 'No qualifying detection',
        cls: 'bg-slate-600/25 text-slate-300 ring-1 ring-slate-500/40',
      }
  }
}

export function analysisModeLabel(mode: string | null | undefined, lang: Language): string {
  if (mode === 'scientific') return lang === 'ar' ? 'الوضع العلمي' : 'Scientific Mode'
  if (mode === 'debug') return lang === 'ar' ? 'وضع التصحيح' : 'Debug Mode'
  return lang === 'ar' ? 'الوضع المرن' : 'Flexible Mode'
}
