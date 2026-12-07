import React, { useEffect, useRef, useState } from 'react'
import { motion } from 'framer-motion'
import {
  AlertTriangle,
  Bot,
  Camera,
  CheckCircle2,
  ChevronDown,
  ChevronUp,
  Download,
  Eye,
  Layers,
  Maximize2,
  Minimize2,
  RefreshCw,
  RotateCcw,
  ScanSearch,
  Sparkles,
  Trash2,
  Upload,
  VideoOff,
  ZoomIn,
  ZoomOut,
} from 'lucide-react'
import { candleApi } from '../api/client'
import { useApp } from '../context/AppContext'
import { tFor } from '../i18n/translations'
import type { EggMetadata, ScanRecord } from '../types/candle'
import { analysisModeLabel, confidenceBadgeInfo, decisionBadgeInfo, formatPctClean, translateWarningCode } from '../utils/decisionUi'

type InputMode = 'upload' | 'snapshot' | 'live'

function blobToBase64(blob: Blob): Promise<string> {
  return new Promise((resolve, reject) => {
    const reader = new FileReader()
    reader.onloadend = () => {
      const s = String(reader.result || '')
      const idx = s.indexOf(',')
      resolve(idx >= 0 ? s.slice(idx + 1) : s)
    }
    reader.onerror = reject
    reader.readAsDataURL(blob)
  })
}

export const ScanStudioPage: React.FC = () => {
  const { lang, analysisMode, eggScanMode, setEggScanMode, detectionThreshold, addScan, activeScan, setWorkspace, explainScanWithAi, pushToast } = useApp()
  const t = tFor(lang)

  const [mode, setMode] = useState<InputMode>('upload')
  const [selectedFile, setSelectedFile] = useState<File | null>(null)
  const [previewUrl, setPreviewUrl] = useState<string | null>(null)
  const [analyzing, setAnalyzing] = useState(false)
  const [dragActive, setDragActive] = useState(false)
  const [showOverlay, setShowOverlay] = useState(true)
  const [zoom, setZoom] = useState(1)
  const [fullscreen, setFullscreen] = useState(false)
  const [qualityOpen, setQualityOpen] = useState(false)
  const [techOpen, setTechOpen] = useState(() => analysisMode === 'debug')
  const [limitsOpen, setLimitsOpen] = useState(false)
  const [selectedEggIdx, setSelectedEggIdx] = useState(0)
  const [lastResult, setLastResult] = useState<ScanRecord | null>(activeScan)

  // Optional Egg Metadata
  const [metaOpen, setMetaOpen] = useState(false)
  const [eggMeta, setEggMeta] = useState<EggMetadata>({
    egg_source: 'unknown',
    incubation_status: 'unknown',
    incubation_day: null,
    storage_condition: 'unknown',
    shell_color: 'unknown',
    notes: '',
  })

  // Camera snapshot + multi-frame burst state
  const videoRef = useRef<HTMLVideoElement | null>(null)
  const streamRef = useRef<MediaStream | null>(null)
  const [cameraActive, setCameraActive] = useState(false)
  const [cameraError, setCameraError] = useState<string | null>(null)
  const [multiframeMode, setMultiframeMode] = useState(() => analysisMode === 'scientific')
  const [showCameraGuide, setShowCameraGuide] = useState(false)
  const fileInputRef = useRef<HTMLInputElement | null>(null)

  useEffect(() => {
    setTechOpen(analysisMode === 'debug')
    setMultiframeMode(analysisMode === 'scientific')
  }, [analysisMode])

  useEffect(() => {
    return () => {
      streamRef.current?.getTracks().forEach((tr) => tr.stop())
    }
  }, [])

  const stopCamera = () => {
    streamRef.current?.getTracks().forEach((tr) => tr.stop())
    streamRef.current = null
    setCameraActive(false)
  }

  const startCamera = async () => {
    setCameraError(null)
    try {
      const stream = await navigator.mediaDevices.getUserMedia({ video: { facingMode: 'environment' }, audio: false })
      streamRef.current = stream
      setCameraActive(true)
      window.setTimeout(() => {
        if (videoRef.current) {
          videoRef.current.srcObject = stream
        }
      }, 50)
    } catch (err) {
      setCameraError(err instanceof Error ? err.message : 'Camera access denied or unavailable.')
    }
  }

  const handleFileSelect = (file: File | null) => {
    if (!file) return
    const validTypes = ['image/jpeg', 'image/png', 'image/jpg']
    if (!validTypes.includes(file.type.toLowerCase()) && !/\.(jpe?g|png)$/i.test(file.name)) {
      pushToast({
        kind: 'error',
        title: lang === 'ar' ? 'صيغة غير مدعومة' : 'Unsupported file format',
        detail: 'Use .jpg, .jpeg, or .png',
      })
      return
    }
    if (file.size > 10 * 1024 * 1024) {
      pushToast({
        kind: 'error',
        title: lang === 'ar' ? 'حجم الصورة كبير جداً' : 'File exceeds 10 MB limit',
      })
      return
    }
    if (previewUrl) URL.revokeObjectURL(previewUrl)
    setSelectedFile(file)
    setPreviewUrl(URL.createObjectURL(file))
    setZoom(1)
  }

  const cleanMetaPayload = (): EggMetadata => ({
    egg_source: eggMeta.egg_source || 'unknown',
    incubation_status: eggMeta.incubation_status || 'unknown',
    incubation_day: eggMeta.incubation_day,
    storage_condition: eggMeta.storage_condition || 'unknown',
    shell_color: eggMeta.shell_color || 'unknown',
    notes: eggMeta.notes?.trim() ? eggMeta.notes.trim() : null,
  })

  const runAnalysis = async (blob: Blob, name: string, sourceMode: 'upload' | 'snapshot') => {
    if (analyzing) return
    setAnalyzing(true)
    try {
      const [pred, origB64] = await Promise.all([
        candleApi.predict(blob, name, cleanMetaPayload(), {
          analysisMode,
          confThreshold: detectionThreshold,
          eggScanMode,
        }),
        blobToBase64(blob),
      ])
      const record: ScanRecord = {
        ...pred,
        scan_id: pred.scan_id || `scan_${Date.now().toString(36)}`,
        scan_timestamp: pred.scan_timestamp || new Date().toISOString(),
        original_image_b64: origB64,
        file_name: name,
        source_mode: sourceMode,
      }
      setLastResult(record)
      setSelectedEggIdx(0)
      addScan(record)
      setShowOverlay(true)
      setZoom(1)
      const badge = decisionBadgeInfo(pred.decision_status, lang)
      pushToast({
        kind: pred.decision_accepted ? 'success' : 'warning',
        title: `${badge.label}${pred.confidence != null ? ` (${Math.round(pred.confidence * 100)}%)` : ''}`,
        detail: pred.mock ? t.common.mockMode : t.common.realMode,
      })
    } catch (err) {
      pushToast({
        kind: 'error',
        title: lang === 'ar' ? 'فشل التحليل' : 'Scan failed',
        detail: err instanceof Error ? err.message : 'Unknown error',
      })
    } finally {
      setAnalyzing(false)
    }
  }

  const grabVideoBlob = async (vid: HTMLVideoElement): Promise<Blob | null> => {
    const canvas = document.createElement('canvas')
    canvas.width = vid.videoWidth
    canvas.height = vid.videoHeight
    const ctx = canvas.getContext('2d')
    if (!ctx) return null
    ctx.drawImage(vid, 0, 0)
    return new Promise<Blob | null>((res) => canvas.toBlob(res, 'image/jpeg', 0.92))
  }

  const captureSnapshot = async () => {
    const vid = videoRef.current
    if (!vid || !vid.videoWidth || analyzing) return

    if (!multiframeMode) {
      const blob = await grabVideoBlob(vid)
      if (!blob) return
      const url = URL.createObjectURL(blob)
      if (previewUrl) URL.revokeObjectURL(previewUrl)
      setPreviewUrl(url)
      setSelectedFile(null)
      await runAnalysis(blob, `snapshot_${Date.now()}.jpg`, 'snapshot')
      return
    }

    // Multi-frame burst capture (3 frames, 320ms apart, unmodified raw video frames)
    setAnalyzing(true)
    try {
      const blobs: Blob[] = []
      for (let i = 0; i < 3; i++) {
        const b = await grabVideoBlob(vid)
        if (b) blobs.push(b)
        if (i < 2) await new Promise((r) => setTimeout(r, 320))
      }
      if (blobs.length < 2) {
        if (blobs[0]) await runAnalysis(blobs[0], `snapshot_${Date.now()}.jpg`, 'snapshot')
        return
      }
      const url = URL.createObjectURL(blobs[0])
      if (previewUrl) URL.revokeObjectURL(previewUrl)
      setPreviewUrl(url)
      setSelectedFile(null)

      const [pred, origB64] = await Promise.all([
        candleApi.predictMultiframe(blobs, cleanMetaPayload(), {
          analysisMode,
          confThreshold: detectionThreshold,
          eggScanMode,
        }),
        blobToBase64(blobs[0]),
      ])
      const record: ScanRecord = {
        ...pred,
        scan_id: pred.scan_id || `mf_${Date.now().toString(36)}`,
        scan_timestamp: pred.scan_timestamp || new Date().toISOString(),
        original_image_b64: origB64,
        file_name: `multiframe_3x_${Date.now()}.jpg`,
        source_mode: 'multiframe',
      }
      setLastResult(record)
      setSelectedEggIdx(0)
      addScan(record)
      setShowOverlay(true)
      setZoom(1)
      const badge = decisionBadgeInfo(pred.decision_status, lang)
      pushToast({
        kind: pred.decision_accepted ? 'success' : 'warning',
        title: `${badge.label} (3 frames)`,
        detail: pred.multiframe
          ? `Agreement: ${Math.round(pred.multiframe.agreement_ratio * 100)}%`
          : undefined,
      })
    } catch (err) {
      pushToast({
        kind: 'error',
        title: lang === 'ar' ? 'فشل التحليل متعدد الإطارات' : 'Multi-frame capture failed',
        detail: err instanceof Error ? err.message : 'Unknown error',
      })
    } finally {
      setAnalyzing(false)
    }
  }

  const clearSelection = () => {
    if (previewUrl) URL.revokeObjectURL(previewUrl)
    setSelectedFile(null)
    setPreviewUrl(null)
    setLastResult(null)
    setZoom(1)
  }

  const exportJson = () => {
    if (!lastResult) return
    const { annotated_image_b64, original_image_b64, ...clean } = lastResult
    const blob = new Blob([JSON.stringify(clean, null, 2)], { type: 'application/json' })
    const a = document.createElement('a')
    a.href = URL.createObjectURL(blob)
    a.download = `candle_${lastResult.scan_id}.json`
    a.click()
  }

  const activeImageSrc = lastResult
    ? `data:image/jpeg;base64,${showOverlay ? lastResult.annotated_image_b64 : lastResult.original_image_b64}`
    : previewUrl

  const detections = lastResult?.detections ?? []
  const activeDet = detections[selectedEggIdx] ?? detections[0] ?? null
  const displayPred = activeDet?.prediction ?? lastResult?.provisional_prediction ?? lastResult?.prediction
  const displayConf = activeDet?.confidence ?? lastResult?.confidence ?? null
  const displayConfLevel = activeDet?.confidence_level ?? lastResult?.confidence_level ?? 'none'
  const confPct = displayConf != null ? Math.round(displayConf * 100) : 0
  const confDisplay = formatPctClean(displayConf)
  const confBadge = confidenceBadgeInfo(displayConfLevel, lang)
  const ringRadius = 38
  const ringCirc = 2 * Math.PI * ringRadius
  const ringDash = ringCirc - (confPct / 100) * ringCirc
  const badge = lastResult ? decisionBadgeInfo(lastResult.decision_status, lang) : null
  const iq = activeDet?.image_quality ?? lastResult?.image_quality
  const detectedCount = lastResult?.detected_count ?? (detections.length || (lastResult?.detected ? 1 : 0))

  return (
    <div className="space-y-6">
      {/* Header & Mode Selector */}
      <div className="flex flex-col justify-between gap-4 sm:flex-row sm:items-end">
        <div>
          <h2 className="text-xl font-bold tracking-tight sm:text-2xl">{t.scan.title}</h2>
          <p className="mt-1 text-sm text-[var(--text-secondary)]">{t.scan.subtitle}</p>
        </div>

        <div className="flex flex-wrap items-center gap-2">
          <div className="inline-flex rounded-xl border border-[var(--border-subtle)] bg-[var(--bg-surface)] p-1">
            <button
              type="button"
              data-testid="studio-egg-single"
              onClick={() => setEggScanMode('single')}
              className={`rounded-lg px-2.5 py-1.5 text-xs font-medium transition ${
                eggScanMode === 'single'
                  ? 'bg-[var(--bg-elevated)] text-[var(--accent-teal)]'
                  : 'text-[var(--text-secondary)] hover:text-[var(--text-primary)]'
              }`}
            >
              {lang === 'ar' ? 'بيضة واحدة' : 'Single Egg'}
            </button>
            <button
              type="button"
              data-testid="studio-egg-multiple"
              onClick={() => setEggScanMode('multiple')}
              className={`rounded-lg px-2.5 py-1.5 text-xs font-medium transition ${
                eggScanMode === 'multiple'
                  ? 'bg-[var(--bg-elevated)] text-[var(--accent-teal)]'
                  : 'text-[var(--text-secondary)] hover:text-[var(--text-primary)]'
              }`}
            >
              {lang === 'ar' ? 'بيض متعدد' : 'Multiple Eggs'}
            </button>
          </div>

          <div className="inline-flex rounded-xl border border-[var(--border-subtle)] bg-[var(--bg-surface)] p-1">
          {(
            [
              { id: 'upload', label: t.scan.modes.upload, icon: Upload },
              { id: 'snapshot', label: t.scan.modes.snapshot, icon: Camera },
              { id: 'live', label: t.scan.modes.live, icon: VideoOff },
            ] as const
          ).map((m) => {
            const Icon = m.icon
            const active = mode === m.id
            return (
              <button
                key={m.id}
                type="button"
                onClick={() => {
                  setMode(m.id)
                  if (m.id !== 'snapshot') stopCamera()
                }}
                className={`inline-flex items-center gap-2 rounded-lg px-3 py-2 text-xs font-medium transition ${
                  active
                    ? 'bg-[var(--bg-elevated)] text-[var(--accent-amber)] shadow-xs'
                    : 'text-[var(--text-secondary)] hover:text-[var(--text-primary)]'
                }`}
              >
                <Icon className="h-3.5 w-3.5" />
                <span>{m.label}</span>
              </button>
            )
            })}
          </div>
        </div>
      </div>

      {/* Collapsible Egg Context Metadata */}
      <div className="rounded-2xl border border-[var(--border-subtle)] bg-[var(--bg-surface)] px-4 py-3">
        <button
          type="button"
          onClick={() => setMetaOpen((o) => !o)}
          className="flex w-full items-center justify-between text-xs font-semibold"
        >
          <span className="flex items-center gap-2">
            <Layers className="h-4 w-4 text-[var(--accent-teal)]" />
            <span>
              {lang === 'ar'
                ? 'بيانات سياق البيضة (اختيارية — لتقييم ظروف التشغيل دون تغيير ناتج YOLO)'
                : 'Egg Context Metadata (optional — checks operating conditions without altering raw YOLO output)'}
            </span>
          </span>
          {metaOpen ? <ChevronUp className="h-4 w-4" /> : <ChevronDown className="h-4 w-4" />}
        </button>

        {metaOpen && (
          <div className="mt-3 grid gap-3 border-t border-[var(--border-subtle)] pt-3 text-xs sm:grid-cols-2 lg:grid-cols-5">
            <div>
              <label className="mb-1 block text-[var(--text-secondary)]">
                {lang === 'ar' ? 'مصدر البيضة' : 'Egg Source'}
              </label>
              <select
                value={eggMeta.egg_source}
                onChange={(e) => setEggMeta((p) => ({ ...p, egg_source: e.target.value as any }))}
                className="w-full rounded-xl border border-[var(--border-subtle)] bg-[var(--bg-secondary)] px-2.5 py-2"
              >
                <option value="unknown">Unknown</option>
                <option value="hatching_egg">Hatching Egg</option>
                <option value="table_egg">Table / Commercial Egg</option>
              </select>
            </div>
            <div>
              <label className="mb-1 block text-[var(--text-secondary)]">
                {lang === 'ar' ? 'حالة التحضين' : 'Incubation Status'}
              </label>
              <select
                value={eggMeta.incubation_status}
                onChange={(e) => setEggMeta((p) => ({ ...p, incubation_status: e.target.value as any }))}
                className="w-full rounded-xl border border-[var(--border-subtle)] bg-[var(--bg-secondary)] px-2.5 py-2"
              >
                <option value="unknown">Unknown</option>
                <option value="incubated">Incubated</option>
                <option value="not_incubated">Not Incubated</option>
              </select>
            </div>
            <div>
              <label className="mb-1 block text-[var(--text-secondary)]">
                {lang === 'ar' ? 'يوم التحضين' : 'Incubation Day'}
              </label>
              <input
                type="number"
                min={0}
                max={30}
                placeholder="e.g. 7"
                value={eggMeta.incubation_day ?? ''}
                onChange={(e) =>
                  setEggMeta((p) => ({
                    ...p,
                    incubation_day: e.target.value === '' ? null : Number(e.target.value),
                  }))
                }
                className="w-full rounded-xl border border-[var(--border-subtle)] bg-[var(--bg-secondary)] px-2.5 py-2"
              />
            </div>
            <div>
              <label className="mb-1 block text-[var(--text-secondary)]">
                {lang === 'ar' ? 'التخزين' : 'Storage Condition'}
              </label>
              <select
                value={eggMeta.storage_condition}
                onChange={(e) => setEggMeta((p) => ({ ...p, storage_condition: e.target.value as any }))}
                className="w-full rounded-xl border border-[var(--border-subtle)] bg-[var(--bg-secondary)] px-2.5 py-2"
              >
                <option value="unknown">Unknown</option>
                <option value="incubator">Incubator</option>
                <option value="room_temp">Room Temp</option>
                <option value="refrigerated">Refrigerated</option>
              </select>
            </div>
            <div>
              <label className="mb-1 block text-[var(--text-secondary)]">
                {lang === 'ar' ? 'لون القشرة' : 'Shell Color'}
              </label>
              <select
                value={eggMeta.shell_color}
                onChange={(e) => setEggMeta((p) => ({ ...p, shell_color: e.target.value as any }))}
                className="w-full rounded-xl border border-[var(--border-subtle)] bg-[var(--bg-secondary)] px-2.5 py-2"
              >
                <option value="unknown">Unknown</option>
                <option value="white">White</option>
                <option value="brown">Brown</option>
                <option value="tinted">Tinted</option>
              </select>
            </div>
          </div>
        )}
      </div>

      {/* Main Studio Grid */}
      <div className="grid gap-6 xl:grid-cols-[1.35fr_1fr]">
        {/* Left: Input + Dark Analysis Canvas */}
        <div className="space-y-4">
          {mode === 'upload' && (
            <div
              onDragOver={(e) => {
                e.preventDefault()
                setDragActive(true)
              }}
              onDragLeave={() => setDragActive(false)}
              onDrop={(e) => {
                e.preventDefault()
                setDragActive(false)
                handleFileSelect(e.dataTransfer.files?.[0] ?? null)
              }}
              onClick={() => fileInputRef.current?.click()}
              className={`cursor-pointer rounded-2xl border-2 border-dashed p-5 transition ${
                dragActive
                  ? 'border-[var(--accent-amber)] bg-[var(--accent-amber)]/10'
                  : 'border-[var(--border-subtle)] bg-[var(--bg-surface)] hover:border-[var(--accent-teal)]/70'
              }`}
            >
              <input
                ref={fileInputRef}
                type="file"
                accept="image/png,image/jpeg"
                className="hidden"
                onChange={(e) => handleFileSelect(e.target.files?.[0] ?? null)}
              />
              <div className="flex flex-col items-center justify-between gap-4 sm:flex-row">
                <div className="flex items-center gap-3.5">
                  <div className="flex h-11 w-11 shrink-0 items-center justify-center rounded-xl bg-[var(--bg-elevated)] text-[var(--accent-amber)]">
                    <Upload className="h-5 w-5" />
                  </div>
                  <div>
                    <div className="text-sm font-semibold text-[var(--text-primary)]">{t.scan.dropzoneTitle}</div>
                    <div className="mt-0.5 text-xs text-[var(--text-secondary)]">{t.scan.dropzoneHint}</div>
                  </div>
                </div>

                {selectedFile && (
                  <div className="flex items-center gap-2" onClick={(e) => e.stopPropagation()}>
                    <button
                      type="button"
                      onClick={() => fileInputRef.current?.click()}
                      className="rounded-lg border border-[var(--border-subtle)] px-2.5 py-1.5 text-xs font-medium hover:bg-[var(--bg-elevated)]"
                    >
                      {t.scan.replace}
                    </button>
                    <button
                      type="button"
                      onClick={clearSelection}
                      className="rounded-lg border border-[var(--border-subtle)] p-1.5 text-[var(--semantic-error)] hover:bg-[var(--bg-elevated)]"
                      aria-label={t.scan.remove}
                    >
                      <Trash2 className="h-3.5 w-3.5" />
                    </button>
                  </div>
                )}
              </div>
            </div>
          )}

          {mode === 'snapshot' && (
            <div className="space-y-3 rounded-2xl border border-[var(--border-subtle)] bg-[var(--bg-surface)] p-4">
              <div className="flex flex-wrap items-center justify-between gap-3">
                <div className="space-y-1">
                  <div className="text-xs font-semibold text-[var(--text-primary)]">{t.scan.modes.snapshot}</div>
                  <div className="text-[11px] text-[var(--text-secondary)]">
                    {lang === 'ar'
                      ? 'يعمل في الإضاءة العادية أو الغرفة المظلمة ومع وجود اليد • الضوء الخلفي يحسّن الوضوح'
                      : 'Works in bright or dark rooms and with hands visible • Transmitted candling light improves clarity'}
                  </div>
                </div>
                <div className="flex flex-wrap items-center gap-2">
                  <label className="flex items-center gap-1.5 rounded-xl border border-[var(--border-subtle)] bg-[var(--bg-secondary)] px-2.5 py-1.5 text-[11px]">
                    <input
                      data-testid="show-camera-guide-toggle"
                      type="checkbox"
                      checked={showCameraGuide}
                      onChange={(e) => setShowCameraGuide(e.target.checked)}
                      className="accent-[var(--accent-amber)]"
                    />
                    <span>{lang === 'ar' ? 'إظهار دليل الكاميرا' : 'Show Camera Guide'}</span>
                  </label>
                  <label className="flex items-center gap-1.5 rounded-xl border border-[var(--border-subtle)] bg-[var(--bg-secondary)] px-2.5 py-1.5 text-[11px]">
                    <input
                      type="checkbox"
                      checked={multiframeMode}
                      onChange={(e) => setMultiframeMode(e.target.checked)}
                      className="accent-[var(--accent-teal)]"
                    />
                    <span>{lang === 'ar' ? 'تحليل 3 إطارات (اختياري)' : '3-Frame Burst (Optional)'}</span>
                  </label>

                  {!cameraActive ? (
                    <button
                      type="button"
                      onClick={startCamera}
                      className="inline-flex items-center gap-1.5 rounded-xl bg-[var(--accent-amber)] px-3.5 py-2 text-xs font-semibold text-[#080D14]"
                    >
                      <Camera className="h-3.5 w-3.5" />
                      {t.scan.openCamera}
                    </button>
                  ) : (
                    <>
                      <button
                        type="button"
                        onClick={() => void captureSnapshot()}
                        disabled={analyzing}
                        className="inline-flex items-center gap-1.5 rounded-xl bg-[var(--accent-teal)] px-3.5 py-2 text-xs font-semibold text-[#080D14] disabled:opacity-60"
                      >
                        <ScanSearch className="h-3.5 w-3.5" />
                        {analyzing ? t.scan.analyzing : t.scan.captureFrame}
                      </button>
                      <button
                        type="button"
                        onClick={stopCamera}
                        className="rounded-xl border border-[var(--border-subtle)] px-3 py-2 text-xs font-medium"
                      >
                        {t.scan.stopCamera}
                      </button>
                    </>
                  )}
                </div>
              </div>

              {cameraError && (
                <div className="rounded-xl border border-[var(--semantic-error)]/40 bg-[var(--semantic-error)]/10 p-3 text-xs text-[var(--semantic-error)]">
                  {cameraError}
                </div>
              )}

              {cameraActive && (
                <div className="relative overflow-hidden rounded-xl bg-black">
                  <video
                    ref={videoRef}
                    autoPlay
                    playsInline
                    muted
                    className="max-h-80 w-full object-contain"
                  />
                  {/* Optional alignment guide overlay — never restricts capture or modifies frames sent to YOLO */}
                  {showCameraGuide && (
                    <div className="pointer-events-none absolute inset-0 flex items-center justify-center">
                      <svg viewBox="0 0 320 240" className="h-full w-full">
                        <ellipse
                          cx="160"
                          cy="120"
                          rx="54"
                          ry="74"
                          fill="none"
                          stroke="#2DD4BF"
                          strokeWidth="1.8"
                          strokeDasharray="6 5"
                          opacity="0.75"
                        />
                      </svg>
                    </div>
                  )}
                  <div className="pointer-events-none absolute bottom-2 start-2 end-2 flex flex-wrap justify-center gap-1.5 text-[10px]">
                    <span className="rounded-full bg-black/70 px-2.5 py-0.5 text-slate-200">
                      {lang === 'ar' ? 'الإضاءة الجيدة والتركيز يحسّنان الدقة' : 'Steady focus & backlight help clarity'}
                    </span>
                  </div>
                </div>
              )}
            </div>
          )}

          {mode === 'live' && (
            <div className="rounded-2xl border border-[var(--semantic-warning)]/40 bg-[var(--bg-surface)] p-5">
              <div className="flex items-start gap-3">
                <AlertTriangle className="mt-0.5 h-5 w-5 shrink-0 text-[var(--semantic-warning)]" />
                <div>
                  <h3 className="text-sm font-semibold text-[var(--text-primary)]">{t.scan.liveUnavailableTitle}</h3>
                  <p className="mt-1 text-xs leading-relaxed text-[var(--text-secondary)]">{t.scan.liveUnavailableBody}</p>
                  <div className="mt-3 flex flex-wrap gap-2">
                    <button
                      type="button"
                      onClick={() => setMode('snapshot')}
                      className="rounded-xl bg-[var(--accent-amber)] px-3.5 py-2 text-xs font-semibold text-[#080D14]"
                    >
                      {t.scan.modes.snapshot}
                    </button>
                    <button
                      type="button"
                      onClick={() => setMode('upload')}
                      className="rounded-xl border border-[var(--border-subtle)] px-3.5 py-2 text-xs font-medium"
                    >
                      {t.scan.modes.upload}
                    </button>
                  </div>
                </div>
              </div>
            </div>
          )}

          {/* Dark Analysis Canvas */}
          <div className="overflow-hidden rounded-2xl border border-[var(--border-subtle)] bg-[#060A10]">
            <div className="flex flex-wrap items-center justify-between gap-2 border-b border-[#1E2B3D] bg-[#0B111B] px-4 py-2.5 text-xs text-slate-300">
              <div className="flex items-center gap-2">
                {lastResult && (
                  <div className="inline-flex rounded-lg border border-[#233246] bg-[#111B28] p-0.5">
                    <button
                      type="button"
                      onClick={() => setShowOverlay(true)}
                      className={`rounded-md px-2.5 py-1 text-[11px] font-medium transition ${
                        showOverlay ? 'bg-[#1D2D42] text-[#FFB65C]' : 'text-slate-400 hover:text-white'
                      }`}
                    >
                      {t.scan.overlay}
                    </button>
                    <button
                      type="button"
                      onClick={() => setShowOverlay(false)}
                      className={`rounded-md px-2.5 py-1 text-[11px] font-medium transition ${
                        !showOverlay ? 'bg-[#1D2D42] text-[#2DD4BF]' : 'text-slate-400 hover:text-white'
                      }`}
                    >
                      {t.scan.original}
                    </button>
                  </div>
                )}
                {lastResult && (
                  <span className="font-mono-tech text-[11px] text-slate-400">
                    {lastResult.image_width}×{lastResult.image_height}px
                  </span>
                )}
              </div>

              <div className="flex items-center gap-1.5">
                <button
                  type="button"
                  onClick={() => setZoom((z) => Math.max(0.75, +(z - 0.25).toFixed(2)))}
                  disabled={!activeImageSrc}
                  className="rounded-lg p-1.5 text-slate-300 hover:bg-[#162333] disabled:opacity-40"
                >
                  <ZoomOut className="h-3.5 w-3.5" />
                </button>
                <span className="w-11 text-center font-mono-tech text-[11px] tabular-nums">{Math.round(zoom * 100)}%</span>
                <button
                  type="button"
                  onClick={() => setZoom((z) => Math.min(2.5, +(z + 0.25).toFixed(2)))}
                  disabled={!activeImageSrc}
                  className="rounded-lg p-1.5 text-slate-300 hover:bg-[#162333] disabled:opacity-40"
                >
                  <ZoomIn className="h-3.5 w-3.5" />
                </button>
                <button
                  type="button"
                  onClick={() => setZoom(1)}
                  disabled={!activeImageSrc}
                  className="rounded-lg px-2 py-1 text-[11px] text-slate-300 hover:bg-[#162333] disabled:opacity-40"
                >
                  {t.scan.fitView}
                </button>
                <button
                  type="button"
                  onClick={() => setFullscreen((f) => !f)}
                  disabled={!activeImageSrc}
                  className="rounded-lg p-1.5 text-slate-300 hover:bg-[#162333] disabled:opacity-40"
                >
                  {fullscreen ? <Minimize2 className="h-3.5 w-3.5" /> : <Maximize2 className="h-3.5 w-3.5" />}
                </button>
              </div>
            </div>

            <div className="relative flex min-h-[340px] items-center justify-center overflow-auto p-4 sm:min-h-[420px]">
              {activeImageSrc ? (
                <div className="relative inline-block overflow-hidden rounded-xl">
                  <img
                    src={activeImageSrc}
                    alt="Egg candling analysis"
                    style={{ transform: `scale(${zoom})`, transformOrigin: 'center center' }}
                    className="max-h-[400px] w-auto rounded-xl object-contain transition-transform duration-150"
                  />
                  {analyzing && (
                    <div className="pointer-events-none absolute inset-0 bg-[#080D14]/45">
                      <div className="candle-scan-beam h-14 w-full bg-gradient-to-b from-transparent via-[#FFB65C]/45 to-transparent" />
                    </div>
                  )}
                </div>
              ) : (
                <div className="flex flex-col items-center text-center text-slate-400">
                  <Eye className="mb-2.5 h-8 w-8 text-slate-500" />
                  <div className="text-sm font-medium text-slate-300">
                    {lang === 'ar' ? 'منطقة تحليل الصورة' : 'Image Analysis Canvas'}
                  </div>
                  <div className="mt-1 text-xs text-slate-500">
                    {lang === 'ar' ? 'ارفع صورة أو التقط لقطة لعرض النتيجة هنا' : 'Upload or capture an image to begin analysis'}
                  </div>
                </div>
              )}
            </div>

            {selectedFile && (
              <div className="flex items-center justify-between border-t border-[#1E2B3D] bg-[#0B111B] px-4 py-3">
                <span className="truncate text-xs text-slate-300">{selectedFile.name}</span>
                <button
                  type="button"
                  disabled={analyzing}
                  onClick={() => void runAnalysis(selectedFile, selectedFile.name, 'upload')}
                  className="inline-flex items-center gap-2 rounded-xl bg-[var(--accent-amber)] px-4 py-2 text-xs font-semibold text-[#080D14] transition hover:brightness-105 disabled:opacity-60"
                >
                  {analyzing ? (
                    <>
                      <RefreshCw className="h-3.5 w-3.5 animate-spin" />
                      {t.scan.analyzing}
                    </>
                  ) : (
                    <>
                      <Sparkles className="h-3.5 w-3.5" />
                      {t.scan.analyzeBtn}
                    </>
                  )}
                </button>
              </div>
            )}
          </div>
        </div>

        {/* Right: Decision & Analysis Result Panel */}
        <div className="space-y-4">
          {!lastResult ? (
            <div className="flex h-full min-h-[340px] flex-col items-center justify-center rounded-2xl border border-[var(--border-subtle)] bg-[var(--bg-surface)] p-8 text-center">
              <ScanSearch className="mb-3 h-9 w-9 text-[var(--accent-amber)]" />
              <div className="text-base font-semibold text-[var(--text-primary)]">
                {lang === 'ar' ? 'جاهز لفحص البيضة' : 'Ready for Inference'}
              </div>
              <p className="mt-1.5 max-w-sm text-xs leading-relaxed text-[var(--text-secondary)]">
                {lang === 'ar'
                  ? 'اختر صورة تشميع واضغط «تحليل البيضة» لعرض قرار التطبيق، المخرجات الخام، جودة الصورة، والتفسير العلمي.'
                  : 'Select a candled egg image and click Analyze Egg to inspect decision status, raw YOLO output, ROI quality metrics, and recommendations.'}
              </p>
            </div>
          ) : (
            <motion.div
              key={lastResult.scan_id}
              initial={{ opacity: 0, y: 10 }}
              animate={{ opacity: 1, y: 0 }}
              transition={{ duration: 0.25 }}
              className="space-y-4 rounded-2xl border border-[var(--border-subtle)] bg-[var(--bg-surface)] p-5"
            >
              {lastResult.mock && (
                <div className="flex items-start gap-2.5 rounded-xl border border-[var(--semantic-warning)]/40 bg-[var(--semantic-warning)]/10 p-3 text-xs text-[var(--semantic-warning)]">
                  <AlertTriangle className="mt-0.5 h-4 w-4 shrink-0" />
                  <span>{t.scan.mockNotice}</span>
                </div>
              )}

              {/* Primary Simplified Result Header */}
              <div className="flex items-center justify-between gap-4">
                <div>
                  <div className="flex flex-wrap items-center gap-2 text-xs font-medium text-[var(--text-secondary)]">
                    <span>{lastResult.mock ? t.common.mockMode : t.common.realMode}</span>
                    <span>•</span>
                    <span>{analysisModeLabel(lastResult.analysis_mode ?? analysisMode, lang)}</span>
                    {detectedCount > 0 && (
                      <>
                        <span>•</span>
                        <span>
                          {lang === 'ar' ? `البيض المكتشف: ${detectedCount}` : `Detected eggs: ${detectedCount}`}
                        </span>
                      </>
                    )}
                  </div>

                  <div className="mt-2 flex flex-wrap items-center gap-2">
                    {lastResult.detected ? (
                      <span
                        data-testid="primary-prediction-label"
                        className="inline-flex items-center rounded-full bg-[var(--bg-elevated)] px-3.5 py-1 text-base font-bold text-[var(--text-primary)] ring-1 ring-[var(--border-subtle)]"
                      >
                        {displayPred}
                      </span>
                    ) : (
                      <span className={`inline-flex items-center rounded-full px-3.5 py-1 text-sm font-bold ${badge!.cls}`}>
                        {badge!.label}
                      </span>
                    )}
                    {lastResult.detected && (
                      <span data-testid="confidence-level-badge" className={`inline-flex items-center rounded-full px-2.5 py-0.5 text-[11px] font-semibold ${confBadge.cls}`}>
                        {confBadge.label}
                      </span>
                    )}
                    {iq && (
                      <span
                        className={`inline-flex items-center rounded-full px-2.5 py-0.5 text-[11px] font-semibold capitalize ${
                          iq.status === 'good'
                            ? 'bg-[var(--semantic-success)]/20 text-[var(--semantic-success)]'
                            : iq.status === 'warning'
                              ? 'bg-[var(--semantic-warning)]/20 text-[var(--semantic-warning)]'
                              : 'bg-[var(--semantic-error)]/20 text-[var(--semantic-error)]'
                        }`}
                      >
                        {t.common.quality}: {iq.status}
                      </span>
                    )}
                  </div>

                  <p className="mt-2 text-xs leading-relaxed text-[var(--text-secondary)]">{lastResult.message}</p>
                  {lastResult.detected && !lastResult.scientifically_verified && (
                    <p className="mt-1 text-[11px] text-[var(--semantic-warning)]">
                      {lang === 'ar'
                        ? 'توقع مبدئي للموديل — غير مؤكد بيولوجياً بعد.'
                        : 'Provisional model prediction — not independently biologically verified.'}
                    </p>
                  )}
                </div>

                {lastResult.detected && displayConf != null && (
                  <div className="relative flex h-24 w-24 shrink-0 items-center justify-center">
                    <svg className="h-24 w-24 -rotate-90" viewBox="0 0 92 92">
                      <circle cx="46" cy="46" r={ringRadius} stroke="var(--border-subtle)" strokeWidth="7" fill="none" />
                      <motion.circle
                        cx="46"
                        cy="46"
                        r={ringRadius}
                        stroke={badge!.ringColor}
                        strokeWidth="7"
                        strokeLinecap="round"
                        fill="none"
                        strokeDasharray={ringCirc}
                        initial={{ strokeDashoffset: ringCirc }}
                        animate={{ strokeDashoffset: ringDash }}
                        transition={{ duration: 0.55, ease: 'easeOut' }}
                      />
                    </svg>
                    <div className="absolute text-center">
                      <div className="text-lg font-bold tabular-nums">{confDisplay}</div>
                      <div className="text-[10px] text-[var(--text-secondary)]">{t.common.confidence}</div>
                    </div>
                  </div>
                )}
              </div>

              {/* Multi-Egg Selector when >1 egg is detected */}
              {detections.length > 1 && (
                <div data-testid="multi-egg-selector" className="rounded-xl border border-[var(--border-subtle)] bg-[var(--bg-secondary)] p-3 text-xs space-y-2">
                  <div className="font-semibold text-[var(--text-primary)]">
                    {lang === 'ar' ? `تم اكتشاف ${detections.length} بيضات — اختر بيضة:` : `${detections.length} Eggs Detected — Select Egg:`}
                  </div>
                  <div className="flex flex-wrap gap-2">
                    {detections.map((d, idx) => (
                      <button
                        key={idx}
                        type="button"
                        onClick={() => setSelectedEggIdx(idx)}
                        className={`rounded-lg px-2.5 py-1.5 text-[11px] font-semibold transition ${
                          selectedEggIdx === idx
                            ? 'bg-[var(--accent-amber)] text-[#080D14]'
                            : 'border border-[var(--border-subtle)] bg-[var(--bg-surface)] text-[var(--text-primary)] hover:bg-[var(--bg-elevated)]'
                        }`}
                      >
                        #{idx + 1} {d.prediction} ({formatPctClean(d.confidence)})
                      </button>
                    ))}
                  </div>
                </div>
              )}

              {/* Multi-frame Stability & Majority Summary */}
              {lastResult.multiframe && (
                <div className="rounded-xl border border-[var(--accent-teal)]/35 bg-[var(--accent-teal)]/10 p-3 text-xs">
                  <div className="flex items-center justify-between font-semibold">
                    <span>{lang === 'ar' ? 'ملخص الإطارات المتعددة' : 'Multi-Frame Summary'}</span>
                    <span className="tabular-nums">
                      {formatPctClean(lastResult.multiframe.agreement_ratio)} ({lastResult.multiframe.frame_count} frames)
                    </span>
                  </div>
                  <div className="mt-1 text-[11px] text-[var(--text-secondary)]">
                    {lastResult.multiframe.stable
                      ? 'Consistent predictions across frames (stability indicator, not biological proof).'
                      : lastResult.multiframe.majority_prediction
                        ? `Frames partially disagreed — provisional majority: ${lastResult.multiframe.majority_prediction}.`
                        : 'Contradictory frame detections — no clear majority.'}
                  </div>
                </div>
              )}

              {/* Collapsible Image Quality Details & Advisory Recommendations */}
              {(iq || (lastResult.warning_reasons?.length ?? 0) > 0) && (
                <div className="rounded-xl border border-[var(--border-subtle)] bg-[var(--bg-secondary)]">
                  <button
                    type="button"
                    data-testid="quality-details-toggle"
                    onClick={() => setQualityOpen((o) => !o)}
                    className="flex w-full items-center justify-between px-3.5 py-2.5 text-xs font-semibold text-[var(--text-secondary)] hover:text-[var(--text-primary)]"
                  >
                    <span>
                      {lang === 'ar' ? 'تفاصيل جودة الصورة والملاحظات' : 'Image Quality Details & Advisory Tips'}
                    </span>
                    {qualityOpen ? <ChevronUp className="h-4 w-4" /> : <ChevronDown className="h-4 w-4" />}
                  </button>

                  {qualityOpen && (
                    <div data-testid="quality-details-panel" className="space-y-2.5 border-t border-[var(--border-subtle)] p-3 text-xs">
                      {(lastResult.warning_reasons?.length ?? 0) > 0 && (
                        <ul data-testid="human-warnings-list" className="list-disc space-y-1 ps-4 text-[11px] text-[var(--text-primary)]">
                          {lastResult.warning_reasons!.map((w) => (
                            <li key={w}>{translateWarningCode(w, lang)}</li>
                          ))}
                        </ul>
                      )}
                      {iq && (
                        <div className="grid grid-cols-2 gap-2 text-[11px] tabular-nums text-[var(--text-secondary)]">
                          <div>ROI Overexposed: <strong>{iq.roi_overexposed_fraction != null ? `${(iq.roi_overexposed_fraction * 100).toFixed(1)}%` : '—'}</strong></div>
                          <div>ROI Saturated: <strong>{iq.roi_saturated_fraction != null ? `${(iq.roi_saturated_fraction * 100).toFixed(1)}%` : '—'}</strong></div>
                          <div>BG Interference: <strong>{iq.background_interference_fraction != null ? `${(iq.background_interference_fraction * 100).toFixed(1)}%` : '—'}</strong></div>
                          <div>Egg Coverage: <strong>{iq.bbox_area_ratio != null ? `${(iq.bbox_area_ratio * 100).toFixed(1)}%` : '—'}</strong></div>
                          <div>ROI Contrast: <strong>{iq.roi_contrast_std ?? iq.contrast_std}</strong></div>
                          <div>Partial Clipping: <strong>{iq.partial_visibility ? 'Yes' : 'No'}</strong></div>
                        </div>
                      )}
                    </div>
                  )}
                </div>
              )}

              {/* Collapsible Technical & Debug Details Accordion */}
              <div className="rounded-xl border border-[var(--border-subtle)] bg-[var(--bg-secondary)]">
                <button
                  type="button"
                  data-testid="scan-tech-toggle"
                  onClick={() => setTechOpen((o) => !o)}
                  className="flex w-full items-center justify-between px-3.5 py-2.5 text-xs font-semibold text-[var(--text-secondary)] hover:text-[var(--text-primary)]"
                >
                  <span>{lang === 'ar' ? 'التفاصيل التقنية والقياسات' : 'Technical Details'}</span>
                  {techOpen ? <ChevronUp className="h-4 w-4" /> : <ChevronDown className="h-4 w-4" />}
                </button>

                {techOpen && (
                  <div data-testid="scan-tech-panel" className="space-y-3 border-t border-[var(--border-subtle)] p-3 text-xs">
                    {lastResult.detected && (
                      <div className="flex flex-wrap gap-3 text-[11px] text-[var(--text-secondary)] tabular-nums">
                        <span>Model: <strong className="font-mono-tech text-[var(--text-primary)]">{lastResult.model_version || lastResult.model_identifier || '—'}</strong></span>
                        <span>Mode: <strong className="font-mono-tech text-[var(--text-primary)]">{lastResult.analysis_mode || analysisMode} ({lastResult.egg_scan_mode || eggScanMode})</strong></span>
                        <span>Raw Class ID: <strong className="font-mono-tech text-[var(--text-primary)]">{activeDet?.raw_class_id ?? lastResult.raw_class_id}</strong></span>
                        <span>Serving Label: <strong className="text-[var(--text-primary)]">{displayPred}</strong></span>
                        <span>Checkpoint Label: <strong className="text-[var(--text-primary)]">{activeDet?.checkpoint_label || lastResult.checkpoint_label || '—'}</strong></span>
                        <span>Det Thr: <strong className="font-mono-tech">{formatPctClean(lastResult.detection_threshold ?? detectionThreshold)}</strong></span>
                      </div>
                    )}

                    <div className="grid grid-cols-3 gap-2 text-[11px]">
                      <div className="rounded-lg border border-[var(--border-subtle)] bg-[var(--bg-surface)] p-2">
                        <div className="text-[10px] text-[var(--text-secondary)]">{t.common.scanId}</div>
                        <div className="mt-0.5 truncate font-mono-tech font-semibold">{lastResult.scan_id}</div>
                      </div>
                      <div className="rounded-lg border border-[var(--border-subtle)] bg-[var(--bg-surface)] p-2">
                        <div className="text-[10px] text-[var(--text-secondary)]">{t.common.latency}</div>
                        <div className="mt-0.5 font-semibold tabular-nums">{lastResult.inference_ms.toFixed(1)} ms</div>
                      </div>
                      <div className="rounded-lg border border-[var(--border-subtle)] bg-[var(--bg-surface)] p-2">
                        <div className="text-[10px] text-[var(--text-secondary)]">Sci. Verified</div>
                        <div className="mt-0.5 flex items-center gap-1 font-semibold">
                          {lastResult.scientifically_verified ? (
                            <><CheckCircle2 className="h-3 w-3 text-[var(--semantic-success)]" /> Yes</>
                          ) : (
                            'No (Provisional)'
                          )}
                        </div>
                      </div>
                    </div>

                    {(lastResult.secondary_candidates?.length ?? 0) > 0 && (
                      <div className="rounded-lg border border-[var(--border-subtle)] bg-[var(--bg-surface)] p-2.5 text-[11px] text-[var(--text-secondary)]">
                        <div className="font-semibold text-[var(--text-primary)]">
                          Secondary Candidates (Excluded by Single Egg Mode — not counted as eggs):
                        </div>
                        <div className="mt-1 flex flex-wrap gap-2 font-mono-tech">
                          {lastResult.secondary_candidates!.map((sc, i) => (
                            <span key={i}>
                              #{sc.index + 1} {sc.prediction} ({formatPctClean(sc.confidence)})
                            </span>
                          ))}
                        </div>
                      </div>
                    )}

                    {lastResult.debug_telemetry && (
                      <pre className="overflow-x-auto rounded-lg border border-[var(--border-subtle)] bg-[var(--bg-surface)] p-2.5 font-mono-tech text-[10px] text-[var(--text-secondary)]">
                        {JSON.stringify(lastResult.debug_telemetry, null, 2)}
                      </pre>
                    )}
                  </div>
                )}
              </div>

              {/* Collapsible Scientific Limitations */}
              <div className="rounded-xl border border-[var(--border-subtle)] bg-[var(--bg-secondary)]">
                <button
                  type="button"
                  data-testid="limitations-toggle"
                  onClick={() => setLimitsOpen((o) => !o)}
                  className="flex w-full items-center justify-between px-3.5 py-2.5 text-xs font-semibold text-[var(--text-secondary)] hover:text-[var(--text-primary)]"
                >
                  <span>{lang === 'ar' ? 'الحدود العلمية والتوضيحات' : 'Scientific Limitations'}</span>
                  {limitsOpen ? <ChevronUp className="h-4 w-4" /> : <ChevronDown className="h-4 w-4" />}
                </button>
                {limitsOpen && (
                  <div className="border-t border-[var(--border-subtle)] p-3 text-[11px] leading-relaxed text-[var(--text-secondary)]">
                    {lang === 'ar'
                      ? 'النتيجة تعكس توقع موديل الرؤية الحاسوبية وليست تأكيداً بيولوجياً. التشميع الضوئي قبل اليوم الخامس أو بدون إضاءة خلفية نافذة قد لا يُظهر التراكيب الداخلية بوضوح. تسمية الكلاسات ما زالت بانتظار المراجعة المستقلة من خبير دواجن.'
                      : 'Predictions are AI detector estimates rather than verified biological diagnoses. Candling before incubation day 5 or without transmitted light limits internal visibility, and biological class labels await independent poultry-expert validation.'}
                  </div>
                )}
              </div>

              {/* Result Actions */}
              <div className="flex flex-wrap gap-2.5 pt-1">
                <button
                  type="button"
                  onClick={() => void explainScanWithAi(lastResult, detections.length > 1 ? selectedEggIdx : undefined)}
                  className="inline-flex flex-1 items-center justify-center gap-2 rounded-xl bg-[var(--accent-teal)] px-4 py-2.5 text-xs font-semibold text-[#080D14] transition hover:brightness-105"
                >
                  <Bot className="h-4 w-4" />
                  {t.common.explainAi}
                </button>
                <button
                  type="button"
                  onClick={clearSelection}
                  className="inline-flex items-center gap-1.5 rounded-xl border border-[var(--border-subtle)] px-3 py-2.5 text-xs font-medium hover:bg-[var(--bg-elevated)]"
                >
                  <RotateCcw className="h-3.5 w-3.5" />
                  {t.common.clear}
                </button>
                <button
                  type="button"
                  onClick={exportJson}
                  className="inline-flex items-center gap-1.5 rounded-xl border border-[var(--border-subtle)] px-3 py-2.5 text-xs font-medium hover:bg-[var(--bg-elevated)]"
                >
                  <Download className="h-3.5 w-3.5" />
                  {t.common.exportJson}
                </button>
              </div>
              <button
                type="button"
                onClick={() => setWorkspace('history')}
                className="w-full rounded-xl border border-[var(--border-subtle)] py-2 text-xs font-medium text-[var(--text-secondary)] hover:bg-[var(--bg-elevated)] hover:text-[var(--text-primary)]"
              >
                {t.nav.history} →
              </button>
            </motion.div>
          )}
        </div>
      </div>

      {fullscreen && activeImageSrc && (
        <div
          onClick={() => setFullscreen(false)}
          className="fixed inset-0 z-50 flex items-center justify-center bg-black/85 p-6 backdrop-blur-sm"
        >
          <img src={activeImageSrc} alt="Fullscreen scan" className="max-h-[90vh] max-w-[92vw] rounded-2xl object-contain" />
        </div>
      )}
    </div>
  )
}
