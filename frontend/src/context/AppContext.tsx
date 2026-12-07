import React, { createContext, useCallback, useContext, useEffect, useMemo, useRef, useState } from 'react'
import { candleApi } from '../api/client'
import type {
  AnalysisMode,
  ChatMessage,
  DatasetInfoPayload,
  EggScanMode,
  HealthResponse,
  Language,
  ModelInfoPayload,
  ScanContext,
  ScanRecord,
  ThemeMode,
  ToastItem,
  WorkspaceId,
} from '../types/candle'

function makeId(prefix = 'id'): string {
  return `${prefix}_${Math.random().toString(36).slice(2, 10)}`
}

export function scanRecordToContext(s: ScanRecord | null): ScanContext | null {
  if (!s) return null
  return {
    detected: s.detected,
    prediction: s.prediction,
    confidence: s.confidence,
    confidence_level: s.confidence_level,
    analysis_mode: s.analysis_mode,
    egg_scan_mode: s.egg_scan_mode,
    scientifically_verified: s.scientifically_verified,
    quality_status: s.quality_status,
    quality_warnings: s.quality_warnings,
    detections: s.detections,
    secondary_candidates: s.secondary_candidates,
    detected_count: s.detected_count,
    scan_id: s.scan_id,
    mock: s.mock,
    box_xyxy: s.box_xyxy,
    image_width: s.image_width,
    image_height: s.image_height,
    inference_ms: s.inference_ms,
    model_identifier: s.model_identifier,
    model_sha256: s.model_sha256,
    model_version: s.model_version,
    class_mapping_used: s.class_mapping_used,
    scan_timestamp: s.scan_timestamp,
    image_quality_status: s.image_quality_status,
    image_quality: s.image_quality,
    raw_class_id: s.raw_class_id,
    mapping_verified: s.mapping_verified,
    mapping_warning: s.mapping_warning,
    provisional_prediction: s.provisional_prediction,
    checkpoint_label: s.checkpoint_label,
    decision_status: s.decision_status,
    decision_accepted: s.decision_accepted,
    acceptance_threshold: s.acceptance_threshold,
    warning_reasons: s.warning_reasons,
    recommendations: s.recommendations,
    egg_metadata: s.egg_metadata,
    multiframe: s.multiframe,
  }
}

interface AppContextValue {
  theme: ThemeMode
  setTheme: (t: ThemeMode) => void
  toggleTheme: () => void
  lang: Language
  setLang: (l: Language) => void
  analysisMode: AnalysisMode
  setAnalysisMode: (m: AnalysisMode) => void
  eggScanMode: EggScanMode
  setEggScanMode: (m: EggScanMode) => void
  detectionThreshold: number
  setDetectionThreshold: (v: number) => void
  resetAnalysisSettings: () => void
  workspace: WorkspaceId
  setWorkspace: (w: WorkspaceId) => void
  sessionId: string
  health: HealthResponse | null
  healthError: string | null
  refreshHealth: () => Promise<void>
  scans: ScanRecord[]
  activeScan: ScanRecord | null
  setActiveScanId: (id: string | null) => void
  addScan: (rec: ScanRecord) => void
  clearScans: () => void
  messages: ChatMessage[]
  chatBusy: boolean
  thinkingStage: number
  sendChatMessage: (text: string, overrideScan?: ScanRecord | null) => Promise<void>
  regenerateAssistantMessage: (assistantMsgId: string) => Promise<void>
  resetChat: () => Promise<void>
  explainScanWithAi: (scan: ScanRecord, selectedEggIdx?: number) => Promise<void>
  modelInfo: ModelInfoPayload | null
  datasetInfo: DatasetInfoPayload | null
  refreshInsights: () => Promise<void>
  toasts: ToastItem[]
  pushToast: (t: Omit<ToastItem, 'id'>) => void
  dismissToast: (id: string) => void
}

const AppContext = createContext<AppContextValue | null>(null)

const SETTINGS_SCHEMA_VERSION = '2'

function readInitialSettings(): { mode: AnalysisMode; eggScanMode: EggScanMode; threshold: number } {
  const savedMode = localStorage.getItem('candle_analysis_mode')
  const mode: AnalysisMode = savedMode === 'scientific' || savedMode === 'debug' ? savedMode : 'flexible'
  const ver = localStorage.getItem('candle_settings_version')
  if (ver !== SETTINGS_SCHEMA_VERSION) {
    // Migrate legacy cached defaults (e.g. 0.15) cleanly to 0.50 flexible / single egg mode
    const migratedThr = mode === 'scientific' ? 0.25 : 0.5
    localStorage.setItem('candle_settings_version', SETTINGS_SCHEMA_VERSION)
    localStorage.setItem('candle_det_threshold', String(migratedThr))
    localStorage.setItem('candle_egg_scan_mode', 'single')
    return { mode, eggScanMode: 'single', threshold: migratedThr }
  }
  const savedEggMode = localStorage.getItem('candle_egg_scan_mode')
  const eggScanMode: EggScanMode = savedEggMode === 'multiple' ? 'multiple' : 'single'
  const rawThr = localStorage.getItem('candle_det_threshold')
  const parsed = rawThr ? Number(rawThr) : NaN
  const threshold = Number.isFinite(parsed) && parsed >= 0.05 && parsed <= 0.95 ? parsed : mode === 'scientific' ? 0.25 : 0.5
  return { mode, eggScanMode, threshold }
}

export const AppProvider: React.FC<{ children: React.ReactNode }> = ({ children }) => {
  const initialSettings = useMemo(() => readInitialSettings(), [])
  const [theme, setThemeState] = useState<ThemeMode>(() => {
    const saved = localStorage.getItem('candle_theme')
    return saved === 'light' ? 'light' : 'dark'
  })
  const [lang, setLangState] = useState<Language>(() => {
    const saved = localStorage.getItem('candle_lang')
    return saved === 'ar' ? 'ar' : 'en'
  })
  const [analysisMode, setAnalysisModeState] = useState<AnalysisMode>(initialSettings.mode)
  const [eggScanMode, setEggScanModeState] = useState<EggScanMode>(initialSettings.eggScanMode)
  const [detectionThreshold, setDetectionThresholdState] = useState<number>(initialSettings.threshold)
  const [workspace, setWorkspace] = useState<WorkspaceId>('overview')
  const [sessionId, setSessionId] = useState<string>(() => makeId('sess'))
  const [health, setHealth] = useState<HealthResponse | null>(null)
  const [healthError, setHealthError] = useState<string | null>(null)
  const [scans, setScans] = useState<ScanRecord[]>([])
  const [activeScanId, setActiveScanId] = useState<string | null>(null)
  const [messages, setMessages] = useState<ChatMessage[]>([])
  const [chatBusy, setChatBusy] = useState(false)
  const [thinkingStage, setThinkingStage] = useState(0)
  const [modelInfo, setModelInfo] = useState<ModelInfoPayload | null>(null)
  const [datasetInfo, setDatasetInfo] = useState<DatasetInfoPayload | null>(null)
  const [toasts, setToasts] = useState<ToastItem[]>([])
  const abortControllerRef = useRef<AbortController | null>(null)
  const chatEpochRef = useRef(0)

  const dismissToast = useCallback((id: string) => {
    setToasts((prev) => prev.filter((t) => t.id !== id))
  }, [])

  const pushToast = useCallback(
    (t: Omit<ToastItem, 'id'>) => {
      const id = makeId('toast')
      setToasts((prev) => [...prev.slice(-3), { ...t, id }])
      setTimeout(() => dismissToast(id), 4500)
    },
    [dismissToast],
  )

  const setTheme = useCallback((t: ThemeMode) => {
    setThemeState(t)
    localStorage.setItem('candle_theme', t)
  }, [])

  const toggleTheme = useCallback(() => {
    setTheme(theme === 'dark' ? 'light' : 'dark')
  }, [theme, setTheme])

  const setLang = useCallback((l: Language) => {
    setLangState(l)
    localStorage.setItem('candle_lang', l)
  }, [])

  const setAnalysisMode = useCallback((m: AnalysisMode) => {
    setAnalysisModeState(m)
    localStorage.setItem('candle_analysis_mode', m)
    localStorage.setItem('candle_settings_version', SETTINGS_SCHEMA_VERSION)
    setDetectionThresholdState((prev) => {
      if (m === 'scientific' && Math.abs(prev - 0.5) < 0.001) {
        localStorage.setItem('candle_det_threshold', '0.25')
        return 0.25
      }
      if ((m === 'flexible' || m === 'debug') && Math.abs(prev - 0.25) < 0.001) {
        localStorage.setItem('candle_det_threshold', '0.5')
        return 0.5
      }
      return prev
    })
  }, [])

  const setEggScanMode = useCallback((m: EggScanMode) => {
    setEggScanModeState(m)
    localStorage.setItem('candle_egg_scan_mode', m)
    localStorage.setItem('candle_settings_version', SETTINGS_SCHEMA_VERSION)
  }, [])

  const setDetectionThreshold = useCallback((v: number) => {
    const clamped = Math.round(Math.max(0.05, Math.min(0.95, v)) * 100) / 100
    setDetectionThresholdState(clamped)
    localStorage.setItem('candle_det_threshold', String(clamped))
    localStorage.setItem('candle_settings_version', SETTINGS_SCHEMA_VERSION)
  }, [])

  const resetAnalysisSettings = useCallback(() => {
    setAnalysisModeState('flexible')
    setEggScanModeState('single')
    setDetectionThresholdState(0.5)
    localStorage.setItem('candle_analysis_mode', 'flexible')
    localStorage.setItem('candle_egg_scan_mode', 'single')
    localStorage.setItem('candle_det_threshold', '0.5')
    localStorage.setItem('candle_settings_version', SETTINGS_SCHEMA_VERSION)
  }, [])

  useEffect(() => {
    const root = document.documentElement
    root.classList.remove('dark', 'light')
    root.classList.add(theme)
  }, [theme])

  useEffect(() => {
    const root = document.documentElement
    root.lang = lang
    root.dir = lang === 'ar' ? 'rtl' : 'ltr'
  }, [lang])

  const refreshHealth = useCallback(async () => {
    try {
      const h = await candleApi.health()
      setHealth(h)
      setHealthError(null)
    } catch (err) {
      setHealth(null)
      setHealthError(err instanceof Error ? err.message : 'Backend unreachable')
    }
  }, [])

  const refreshInsights = useCallback(async () => {
    try {
      const [mi, di] = await Promise.all([candleApi.modelInfo(), candleApi.datasetInfo()])
      setModelInfo(mi)
      setDatasetInfo(di)
    } catch {
      // handled gracefully in Model & Dataset view
    }
  }, [])

  useEffect(() => {
    void refreshHealth()
    void refreshInsights()
    const timer = window.setInterval(() => void refreshHealth(), 30000)
    return () => window.clearInterval(timer)
  }, [refreshHealth, refreshInsights])

  const activeScan = useMemo(
    () => scans.find((s) => s.scan_id === activeScanId) ?? null,
    [scans, activeScanId],
  )

  const addScan = useCallback((rec: ScanRecord) => {
    setScans((prev) => [rec, ...prev.filter((x) => x.scan_id !== rec.scan_id)].slice(0, 50))
    setActiveScanId(rec.scan_id)
  }, [])

  const clearScans = useCallback(() => {
    setScans([])
    setActiveScanId(null)
  }, [])

  const sendChatMessage = useCallback(
    async (text: string, overrideScan?: ScanRecord | null) => {
      const trimmed = text.trim()
      if (!trimmed || chatBusy) return

      const requestEpoch = chatEpochRef.current
      abortControllerRef.current?.abort()
      const controller = new AbortController()
      abortControllerRef.current = controller

      const userMsg: ChatMessage = {
        id: makeId('u'),
        role: 'user',
        content: trimmed,
        timestamp: new Date().toISOString(),
      }
      const historyPayload = messages.slice(-10).map((m) => ({ role: m.role, content: m.content }))
      const targetScan = overrideScan !== undefined ? overrideScan : activeScan

      setMessages((prev) => [...prev, userMsg])
      setChatBusy(true)
      setThinkingStage(0)

      const t1 = window.setTimeout(() => setThinkingStage(1), 350)
      const t2 = window.setTimeout(() => setThinkingStage(2), 1100)

      try {
        const resp = await candleApi.chat(
          {
            message: trimmed,
            history: historyPayload,
            last_scan: scanRecordToContext(targetScan),
            session_id: sessionId,
            scan_history: scans
              .slice(0, 10)
              .reverse()
              .map((s) => scanRecordToContext(s)!)
              .filter(Boolean),
          },
          controller.signal,
        )
        if (requestEpoch !== chatEpochRef.current) return
        const botMsg: ChatMessage = {
          id: makeId('a'),
          role: 'assistant',
          content: resp.answer,
          timestamp: new Date().toISOString(),
          sources: resp.sources,
          structured_sources: resp.structured_sources,
          intent: resp.intent,
          provider_status: resp.provider_status,
          retrieval_mode: resp.retrieval_mode,
          warnings: resp.warnings,
          rag_ready: resp.rag_ready,
          response_time_ms: resp.response_time_ms,
          follow_up_suggestions: resp.follow_up_suggestions ?? [],
          technical_details: resp.technical_details ?? null,
        }
        setMessages((prev) => [...prev, botMsg])
        if (resp.provider_status && !['ok', 'deterministic'].includes(resp.provider_status)) {
          pushToast({
            kind: 'warning',
            title: lang === 'ar' ? 'تم استخدام الوضع الاحتياطي للرد' : 'Fallback response mode active',
            detail: `Provider status: ${resp.provider_status}`,
          })
        }
      } catch (err) {
        if ((err instanceof DOMException && err.name === 'AbortError') || requestEpoch !== chatEpochRef.current) {
          return
        }
        const msg = err instanceof Error ? err.message : 'Request failed'
        setMessages((prev) => [
          ...prev,
          {
            id: makeId('err'),
            role: 'assistant',
            content:
              lang === 'ar'
                ? `تعذر الاتصال بالخادم: ${msg}`
                : `Unable to reach the Candle backend: ${msg}`,
            timestamp: new Date().toISOString(),
            error: true,
          },
        ])
        pushToast({
          kind: 'error',
          title: lang === 'ar' ? 'فشل إرسال الرسالة' : 'Assistant request failed',
          detail: msg,
        })
      } finally {
        window.clearTimeout(t1)
        window.clearTimeout(t2)
        if (requestEpoch === chatEpochRef.current) {
          setChatBusy(false)
        }
      }
    },
    [chatBusy, messages, activeScan, sessionId, scans, lang, pushToast],
  )

  const regenerateAssistantMessage = useCallback(
    async (assistantMsgId: string) => {
      if (chatBusy) return
      const idx = messages.findIndex((m) => m.id === assistantMsgId)
      if (idx < 0) return
      let userIdx = -1
      for (let i = idx - 1; i >= 0; i--) {
        if (messages[i].role === 'user') {
          userIdx = i
          break
        }
      }
      if (userIdx < 0) return

      const promptText = messages[userIdx].content
      const priorHistory = messages.slice(0, userIdx).slice(-10).map((m) => ({ role: m.role, content: m.content }))
      const requestEpoch = chatEpochRef.current
      abortControllerRef.current?.abort()
      const controller = new AbortController()
      abortControllerRef.current = controller

      setChatBusy(true)
      setThinkingStage(0)
      const t1 = window.setTimeout(() => setThinkingStage(1), 350)
      const t2 = window.setTimeout(() => setThinkingStage(2), 1100)

      try {
        const resp = await candleApi.chat(
          {
            message: promptText,
            history: priorHistory,
            last_scan: scanRecordToContext(activeScan),
            session_id: sessionId,
            scan_history: scans
              .slice(0, 10)
              .reverse()
              .map((s) => scanRecordToContext(s)!)
              .filter(Boolean),
          },
          controller.signal,
        )
        if (requestEpoch !== chatEpochRef.current) return
        const replacement: ChatMessage = {
          id: assistantMsgId,
          role: 'assistant',
          content: resp.answer,
          timestamp: new Date().toISOString(),
          sources: resp.sources,
          structured_sources: resp.structured_sources,
          intent: resp.intent,
          provider_status: resp.provider_status,
          retrieval_mode: resp.retrieval_mode,
          warnings: resp.warnings,
          rag_ready: resp.rag_ready,
          response_time_ms: resp.response_time_ms,
          follow_up_suggestions: resp.follow_up_suggestions ?? [],
          technical_details: resp.technical_details ?? null,
        }
        setMessages((prev) => prev.map((m) => (m.id === assistantMsgId ? replacement : m)))
      } catch (err) {
        if ((err instanceof DOMException && err.name === 'AbortError') || requestEpoch !== chatEpochRef.current) {
          return
        }
        const msg = err instanceof Error ? err.message : 'Request failed'
        pushToast({
          kind: 'error',
          title: lang === 'ar' ? 'فشل إعادة التوليد' : 'Regeneration failed',
          detail: msg,
        })
      } finally {
        window.clearTimeout(t1)
        window.clearTimeout(t2)
        if (requestEpoch === chatEpochRef.current) {
          setChatBusy(false)
        }
      }
    },
    [chatBusy, messages, activeScan, sessionId, scans, lang, pushToast],
  )

  const resetChat = useCallback(async () => {
    chatEpochRef.current += 1
    abortControllerRef.current?.abort()
    abortControllerRef.current = null
    setChatBusy(false)
    setMessages([])
    const prevSid = sessionId
    setSessionId(makeId('sess'))
    try {
      await candleApi.resetChat(prevSid)
    } catch {
      // ignore offline reset failure
    }
    pushToast({
      kind: 'info',
      title: lang === 'ar' ? 'تم بدء محادثة جديدة' : 'Conversation cleared',
    })
  }, [sessionId, lang, pushToast])

  const explainScanWithAi = useCallback(
    async (scan: ScanRecord, selectedEggIdx?: number) => {
      setActiveScanId(scan.scan_id)
      setWorkspace('assistant')
      const count = scan.detected_count ?? scan.detections?.length ?? (scan.detected ? 1 : 0)
      const eggTarget =
        selectedEggIdx != null && count > 1 && scan.detections?.[selectedEggIdx]
          ? scan.detections[selectedEggIdx]
          : null
      const prompt =
        lang === 'ar'
          ? eggTarget
            ? `فسّرلي نتيجة البيضة رقم ${selectedEggIdx! + 1} (${eggTarget.prediction} بثقة ${Math.round(eggTarget.confidence * 100)}%) في الفحص الحالي وقولي أعمل إيه؟`
            : scan.detected
              ? 'فسّرلي نتيجة الفحص الحالي بشكل واضح وقولي أعمل إيه؟'
              : 'لم يتم اكتشاف بيضة في هذا الفحص، أعمل إيه عشان أحسن التصوير؟'
          : eggTarget
            ? `Explain the result for Egg #${selectedEggIdx! + 1} (${eggTarget.prediction} at ${Math.round(eggTarget.confidence * 100)}%) in this scan and tell me what to do next.`
            : scan.detected
              ? 'Explain my current scan result clearly and tell me what I should do next.'
              : 'No egg was detected in this scan. What should I check to get a valid candling scan?'
      await sendChatMessage(prompt, scan)
    },
    [lang, sendChatMessage],
  )

  return (
    <AppContext.Provider
      value={{
        theme,
        setTheme,
        toggleTheme,
        lang,
        setLang,
        analysisMode,
        setAnalysisMode,
        eggScanMode,
        setEggScanMode,
        detectionThreshold,
        setDetectionThreshold,
        resetAnalysisSettings,
        workspace,
        setWorkspace,
        sessionId,
        health,
        healthError,
        refreshHealth,
        scans,
        activeScan,
        setActiveScanId,
        addScan,
        clearScans,
        messages,
        chatBusy,
        thinkingStage,
        sendChatMessage,
        regenerateAssistantMessage,
        resetChat,
        explainScanWithAi,
        modelInfo,
        datasetInfo,
        refreshInsights,
        toasts,
        pushToast,
        dismissToast,
      }}
    >
      {children}
    </AppContext.Provider>
  )
}

export function useApp(): AppContextValue {
  const ctx = useContext(AppContext)
  if (!ctx) throw new Error('useApp must be used inside AppProvider')
  return ctx
}
