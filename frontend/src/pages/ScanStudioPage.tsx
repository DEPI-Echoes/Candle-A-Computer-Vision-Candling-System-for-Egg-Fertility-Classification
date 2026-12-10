import React, { useCallback, useEffect, useMemo, useRef, useState } from 'react'
import { AnimatePresence, motion, useReducedMotion } from 'framer-motion'
import {
  Activity,
  AlertTriangle,
  Bot,
  Camera,
  CheckCircle2,
  ChevronDown,
  ChevronUp,
  Eye,
  EyeOff,
  FlipHorizontal2,
  ImagePlus,
  Layers,
  Maximize2,
  Pause,
  Play,
  RefreshCw,
  RotateCcw,
  Save,
  Sparkles,
  Trash2,
  Video,
  VideoOff,
  X,
  ZoomIn,
  ZoomOut,
} from 'lucide-react'
import { candleApi } from '../api/client'
import { BoundingBoxOverlay } from '../components/BoundingBoxOverlay'
import { useApp } from '../context/AppContext'
import { tFor } from '../i18n/translations'
import type { EggMetadata, PredictResponse, ScanRecord } from '../types/candle'
import {
  confidenceBadgeInfo,
  decisionBadgeInfo,
  formatPctClean,
  translateWarningCode,
} from '../utils/decisionUi'

type InputMode = 'upload' | 'snapshot' | 'live'

function blobToBase64(blob: Blob): Promise<string> {
  return new Promise((resolve, reject) => {
    const reader = new FileReader()
    reader.onloadend = () => {
      const res = String(reader.result || '')
      const idx = res.indexOf(',')
      resolve(idx >= 0 ? res.slice(idx + 1) : res)
    }
    reader.onerror = reject
    reader.readAsDataURL(blob)
  })
}

function sanitizeDisplayName(name: string | undefined | null, fallback = 'egg_image.jpg'): string {
  if (!name) return fallback
  if (name.startsWith('data:') || name.length > 120) return fallback
  return name
}

export const ScanStudioPage: React.FC = () => {
  const {
    lang,
    analysisMode,
    detectionThreshold,
    addScan,
    activeScan,
    setActiveScanId,
    explainScanWithAi,
    pushToast,
  } = useApp()
  const t = tFor(lang)
  const reduceMotion = useReducedMotion()

  const [mode, setMode] = useState<InputMode>('upload')
  const [selectedFile, setSelectedFile] = useState<File | null>(null)
  const [previewUrl, setPreviewUrl] = useState<string | null>(null)
  const [displayName, setDisplayName] = useState<string>('')
  const [lastResult, setLastResult] = useState<ScanRecord | null>(() => activeScan ?? null)
  const [inputGen, setInputGen] = useState<number>(0)
  const [resultGen, setResultGen] = useState<number>(0)
  const [busy, setBusy] = useState(false)
  const [error, setError] = useState<string | null>(null)
  const [showOverlay, setShowOverlay] = useState(true)
  const [zoom, setZoom] = useState(1)
  const [fullscreen, setFullscreen] = useState(false)
  const [dragOver, setDragOver] = useState(false)
  const [showTechnical, setShowTechnical] = useState(analysisMode === 'debug')
  const [showMetadata, setShowMetadata] = useState(false)

  // Optional single-egg metadata
  const [eggSource, setEggSource] = useState<EggMetadata['egg_source']>('unknown')
  const [incubationStatus, setIncubationStatus] = useState<EggMetadata['incubation_status']>('unknown')
  const [incubationDay, setIncubationDay] = useState<string>('')
  const [storageCondition, setStorageCondition] = useState<EggMetadata['storage_condition']>('unknown')
  const [shellColor, setShellColor] = useState<EggMetadata['shell_color']>('unknown')
  const [notes, setNotes] = useState<string>('')

  // Camera & Live Analysis state
  const [cameraActive, setCameraActive] = useState(false)
  const [cameraError, setCameraError] = useState<string | null>(null)
  const [cameras, setCameras] = useState<MediaDeviceInfo[]>([])
  const [selectedCameraId, setSelectedCameraId] = useState<string>('')
  const [mirrored, setMirrored] = useState<boolean>(false)
  const [showCameraGuide, setShowCameraGuide] = useState<boolean>(false)
  const [videoDims, setVideoDims] = useState<{ w: number; h: number }>({ w: 0, h: 0 })
  const [imgDims, setImgDims] = useState<{ w: number; h: number }>({ w: 0, h: 0 })

  const [liveRunning, setLiveRunning] = useState(false)
  const [livePaused, setLivePaused] = useState(false)
  const [liveResult, setLiveResult] = useState<PredictResponse | null>(null)
  const [liveLatencyMs, setLiveLatencyMs] = useState<number | null>(null)
  const [liveFps, setLiveFps] = useState<number | null>(null)

  const [burstFrames, setBurstFrames] = useState<Array<{ blob: Blob; url: string }>>([])

  const fileInputRef = useRef<HTMLInputElement | null>(null)
  const videoRef = useRef<HTMLVideoElement | null>(null)
  const imageStageRef = useRef<HTMLDivElement | null>(null)
  const liveStageRef = useRef<HTMLDivElement | null>(null)
  const streamRef = useRef<MediaStream | null>(null)
  const inputGenRef = useRef<number>(0)
  const predictAbortRef = useRef<AbortController | null>(null)
  const liveAbortRef = useRef<AbortController | null>(null)
  const liveSessionRef = useRef<number>(0)
  const liveInFlightRef = useRef<boolean>(false)
  const liveTimerRef = useRef<number | null>(null)
  const liveMissCountRef = useRef<number>(0)
  const liveLastDetectedRef = useRef<PredictResponse | null>(null)
  const previewUrlRef = useRef<string | null>(null)

  useEffect(() => {
    previewUrlRef.current = previewUrl
  }, [previewUrl])

  useEffect(() => {
    if (analysisMode === 'debug') setShowTechnical(true)
  }, [analysisMode])

  // Sync only when user opens a scan from History while no local file is staged
  useEffect(() => {
    if (activeScan && !selectedFile && !previewUrl && activeScan.scan_id !== lastResult?.scan_id) {
      setLastResult(activeScan)
      setResultGen(inputGenRef.current)
    }
  }, [activeScan, selectedFile, previewUrl, lastResult?.scan_id])

  const clearLiveTimer = () => {
    if (liveTimerRef.current != null) {
      window.clearTimeout(liveTimerRef.current)
      liveTimerRef.current = null
    }
  }

  const stopCamera = useCallback(() => {
    liveSessionRef.current += 1
    clearLiveTimer()
    if (liveAbortRef.current) {
      liveAbortRef.current.abort()
      liveAbortRef.current = null
    }
    liveInFlightRef.current = false
    liveMissCountRef.current = 0
    liveLastDetectedRef.current = null
    setLiveRunning(false)
    setLivePaused(false)
    setLiveResult(null)
    setLiveLatencyMs(null)
    setLiveFps(null)

    if (streamRef.current) {
      streamRef.current.getTracks().forEach((tr) => tr.stop())
      streamRef.current = null
    }
    if (videoRef.current) {
      videoRef.current.srcObject = null
    }
    setVideoDims({ w: 0, h: 0 })
    setCameraActive(false)
  }, [])

  // Cleanup on unmount
  useEffect(() => {
    return () => {
      stopCamera()
      predictAbortRef.current?.abort()
      if (previewUrlRef.current) URL.revokeObjectURL(previewUrlRef.current)
    }
  }, [stopCamera])

  // Attach active MediaStream to <video> whenever cameraActive or mode changes
  useEffect(() => {
    const v = videoRef.current
    const stream = streamRef.current
    if (!cameraActive || !v || !stream) return
    if (v.srcObject !== stream) {
      v.srcObject = stream
    }
    v.play().catch(() => {
      // Autoplay policies handled via muted+playsInline
    })
  }, [cameraActive, mode])

  const refreshCameras = useCallback(async () => {
    if (!navigator.mediaDevices?.enumerateDevices) return
    try {
      const devices = await navigator.mediaDevices.enumerateDevices()
      const videoInputs = devices.filter((d) => d.kind === 'videoinput')
      setCameras(videoInputs)
      if (!selectedCameraId && videoInputs.length > 0) {
        setSelectedCameraId(videoInputs[0].deviceId)
      }
    } catch {
      // Ignore device enumeration errors
    }
  }, [selectedCameraId])

  const mapCameraError = (err: unknown): string => {
    if (!window.isSecureContext) return t.scan.camErrInsecure
    const name = err instanceof DOMException ? err.name : ''
    if (name === 'NotAllowedError' || name === 'PermissionDeniedError') return t.scan.camErrDenied
    if (name === 'NotFoundError' || name === 'DevicesNotFoundError') return t.scan.camErrNotFound
    if (name === 'NotReadableError' || name === 'TrackStartError') return t.scan.camErrInUse
    return err instanceof Error && err.message ? `${t.scan.camErrGeneric} (${err.message})` : t.scan.camErrGeneric
  }

  const startCamera = async (overrideDeviceId?: string) => {
    setCameraError(null)
    if (!navigator.mediaDevices?.getUserMedia) {
      setCameraError(window.isSecureContext ? t.scan.camErrNotFound : t.scan.camErrInsecure)
      return
    }
    stopCamera()
    try {
      const targetId = overrideDeviceId ?? selectedCameraId
      const videoConstraint: MediaTrackConstraints = targetId
        ? { deviceId: { exact: targetId }, width: { ideal: 1280 }, height: { ideal: 720 } }
        : { facingMode: { ideal: 'environment' }, width: { ideal: 1280 }, height: { ideal: 720 } }
      const stream = await navigator.mediaDevices.getUserMedia({ video: videoConstraint, audio: false })
      streamRef.current = stream
      setCameraActive(true)
      await refreshCameras()
    } catch (err) {
      setCameraError(mapCameraError(err))
      setCameraActive(false)
    }
  }

  const metadataPayload = useCallback((): EggMetadata | null => {
    const dayNum = incubationDay.trim() ? Number(incubationDay.trim()) : null
    const hasCustom =
      eggSource !== 'unknown' ||
      incubationStatus !== 'unknown' ||
      dayNum != null ||
      storageCondition !== 'unknown' ||
      shellColor !== 'unknown' ||
      notes.trim().length > 0
    if (!hasCustom) return null
    return {
      egg_source: eggSource,
      incubation_status: incubationStatus,
      incubation_day: dayNum != null && !Number.isNaN(dayNum) ? Math.max(0, Math.min(30, dayNum)) : null,
      storage_condition: storageCondition,
      shell_color: shellColor,
      notes: notes.trim() || null,
    }
  }, [eggSource, incubationStatus, incubationDay, storageCondition, shellColor, notes])

  const handleFileSelect = useCallback(
    (file: File | null) => {
      if (!file) return
      const nextGen = inputGenRef.current + 1
      inputGenRef.current = nextGen
      setInputGen(nextGen)

      if (predictAbortRef.current) {
        predictAbortRef.current.abort()
        predictAbortRef.current = null
      }
      if (previewUrlRef.current) {
        URL.revokeObjectURL(previewUrlRef.current)
      }

      burstFrames.forEach((b) => URL.revokeObjectURL(b.url))
      setBurstFrames([])
      setLastResult(null)
      setActiveScanId(null)
      setError(null)
      setBusy(false)
      setZoom(1)
      setShowOverlay(true)
      setImgDims({ w: 0, h: 0 })

      const url = URL.createObjectURL(file)
      setSelectedFile(file)
      setPreviewUrl(url)
      setDisplayName(sanitizeDisplayName(file.name))

      if (fileInputRef.current) {
        fileInputRef.current.value = ''
      }
    },
    [burstFrames, setActiveScanId],
  )

  const clearSelection = useCallback(() => {
    const nextGen = inputGenRef.current + 1
    inputGenRef.current = nextGen
    setInputGen(nextGen)
    predictAbortRef.current?.abort()
    predictAbortRef.current = null
    if (previewUrlRef.current) {
      URL.revokeObjectURL(previewUrlRef.current)
    }
    burstFrames.forEach((b) => URL.revokeObjectURL(b.url))
    setBurstFrames([])
    setSelectedFile(null)
    setPreviewUrl(null)
    setDisplayName('')
    setLastResult(null)
    setActiveScanId(null)
    setError(null)
    setBusy(false)
    setZoom(1)
    setImgDims({ w: 0, h: 0 })
    if (fileInputRef.current) {
      fileInputRef.current.value = ''
    }
  }, [burstFrames, setActiveScanId])

  const runAnalysis = async (
    blob: Blob,
    fileName: string,
    sourceMode: 'upload' | 'snapshot' | 'live',
    gen: number,
  ) => {
    predictAbortRef.current?.abort()
    const controller = new AbortController()
    predictAbortRef.current = controller
    setBusy(true)
    setError(null)

    try {
      const [res, origB64] = await Promise.all([
        candleApi.predict(blob, fileName, metadataPayload(), {
          analysisMode,
          confThreshold: detectionThreshold,
          includeAnnotated: true,
          inputMode: sourceMode,
          signal: controller.signal,
        }),
        blobToBase64(blob),
      ])

      if (gen !== inputGenRef.current || controller.signal.aborted) {
        return
      }

      const record: ScanRecord = {
        ...res,
        scan_id: res.scan_id || `scan_${Date.now()}`,
        scan_timestamp: res.scan_timestamp || new Date().toISOString(),
        original_image_b64: origB64,
        file_name: sanitizeDisplayName(fileName),
        source_mode: sourceMode,
      }
      setLastResult(record)
      setResultGen(gen)
      addScan(record)

      if (!res.detected) {
        pushToast({ kind: 'info', title: t.scan.noEggDetected, detail: res.message })
      } else if (res.classification_status === 'unavailable') {
        pushToast({ kind: 'warning', title: t.scan.classificationUnavailable, detail: res.message })
      }
    } catch (err) {
      if (err instanceof DOMException && err.name === 'AbortError') return
      if (gen !== inputGenRef.current) return
      const msg = err instanceof Error ? err.message : 'Prediction failed'
      setError(msg)
      pushToast({ kind: 'error', title: 'Scan failed', detail: msg })
    } finally {
      if (gen === inputGenRef.current) {
        setBusy(false)
      }
    }
  }

  const grabVideoBlob = useCallback((): Promise<Blob> => {
    return new Promise((resolve, reject) => {
      const video = videoRef.current
      if (!video || !video.videoWidth || !video.videoHeight) {
        reject(new Error('Camera frame is not ready yet.'))
        return
      }
      const canvas = document.createElement('canvas')
      canvas.width = video.videoWidth
      canvas.height = video.videoHeight
      const ctx = canvas.getContext('2d')
      if (!ctx) {
        reject(new Error('Canvas unavailable'))
        return
      }
      ctx.drawImage(video, 0, 0, canvas.width, canvas.height)
      canvas.toBlob(
        (b) => (b ? resolve(b) : reject(new Error('Could not encode video frame'))),
        'image/jpeg',
        0.9,
      )
    })
  }, [])

  const captureSnapshot = async () => {
    try {
      const blob = await grabVideoBlob()
      const nextGen = inputGenRef.current + 1
      inputGenRef.current = nextGen
      setInputGen(nextGen)
      if (previewUrlRef.current) URL.revokeObjectURL(previewUrlRef.current)
      const url = URL.createObjectURL(blob)
      const file = new File([blob], `snapshot_${Date.now()}.jpg`, { type: 'image/jpeg' })
      setLastResult(null)
      setActiveScanId(null)
      setError(null)
      setSelectedFile(file)
      setPreviewUrl(url)
      setDisplayName(file.name)
      await runAnalysis(blob, file.name, 'snapshot', nextGen)
    } catch (err) {
      setCameraError(err instanceof Error ? err.message : 'Snapshot failed')
    }
  }

  const captureBurst3 = async () => {
    if (!cameraActive) return
    setBusy(true)
    setError(null)
    try {
      const captured: Array<{ blob: Blob; url: string }> = []
      for (let i = 0; i < 3; i++) {
        const blob = await grabVideoBlob()
        captured.push({ blob, url: URL.createObjectURL(blob) })
        if (i < 2) await new Promise((r) => setTimeout(r, 320))
      }
      burstFrames.forEach((b) => URL.revokeObjectURL(b.url))
      setBurstFrames(captured)

      const nextGen = inputGenRef.current + 1
      inputGenRef.current = nextGen
      setInputGen(nextGen)
      const res = await candleApi.predictMultiframe(
        captured.map((c) => c.blob),
        metadataPayload(),
        { analysisMode, confThreshold: detectionThreshold },
      )
      if (nextGen !== inputGenRef.current) return
      const bestIdx = res.multiframe?.best_frame_index ?? 0
      const bestBlob = captured[bestIdx]?.blob ?? captured[0].blob
      const origB64 = await blobToBase64(bestBlob)
      const record: ScanRecord = {
        ...res,
        scan_id: res.scan_id || `burst_${Date.now()}`,
        scan_timestamp: res.scan_timestamp || new Date().toISOString(),
        original_image_b64: origB64,
        file_name: `multiframe_burst_${Date.now()}.jpg`,
        source_mode: 'multiframe',
      }
      setLastResult(record)
      setResultGen(nextGen)
      addScan(record)
    } catch (err) {
      const msg = err instanceof Error ? err.message : 'Multi-frame capture failed'
      setError(msg)
      pushToast({ kind: 'error', title: 'Burst capture failed', detail: msg })
    } finally {
      setBusy(false)
    }
  }

  // Bounded single-flight Live Camera inference loop (~3-5 FPS adaptive)
  const scheduleNextLiveFrame = useCallback(
    (sessionId: number, delayMs: number) => {
      clearLiveTimer()
      liveTimerRef.current = window.setTimeout(async () => {
        if (sessionId !== liveSessionRef.current) return
        if (liveInFlightRef.current) {
          scheduleNextLiveFrame(sessionId, 120)
          return
        }
        const video = videoRef.current
        if (!video || !video.videoWidth || !video.videoHeight) {
          scheduleNextLiveFrame(sessionId, 250)
          return
        }

        liveInFlightRef.current = true
        const controller = new AbortController()
        liveAbortRef.current = controller
        const t0 = performance.now()

        try {
          const blob = await grabVideoBlob()
          if (sessionId !== liveSessionRef.current || controller.signal.aborted) return

          const res = await candleApi.predict(blob, 'live_frame.jpg', metadataPayload(), {
            analysisMode,
            confThreshold: detectionThreshold,
            includeAnnotated: false,
            inputMode: 'live',
            signal: controller.signal,
          })
          if (sessionId !== liveSessionRef.current || controller.signal.aborted) return

          const latency = Math.round(performance.now() - t0)
          setLiveLatencyMs(latency)
          setLiveFps(Math.round((1000 / Math.max(latency, 180)) * 10) / 10)

          if (res.detected) {
            liveMissCountRef.current = 0
            liveLastDetectedRef.current = res
            setLiveResult(res)
          } else {
            liveMissCountRef.current += 1
            if (liveMissCountRef.current >= 2) {
              liveLastDetectedRef.current = null
              setLiveResult(res)
            }
          }

          const nextDelay = Math.max(200, Math.min(900, Math.round(latency * 0.6)))
          scheduleNextLiveFrame(sessionId, nextDelay)
        } catch (err) {
          if (err instanceof DOMException && err.name === 'AbortError') return
          if (sessionId !== liveSessionRef.current) return
          const msg = err instanceof Error ? err.message : 'Live inference error'
          setError(msg)
          scheduleNextLiveFrame(sessionId, 750)
        } finally {
          liveInFlightRef.current = false
        }
      }, delayMs)
    },
    [analysisMode, detectionThreshold, grabVideoBlob, metadataPayload],
  )

  const startLiveAnalysis = async () => {
    setError(null)
    if (!cameraActive) {
      await startCamera()
    }
    const sid = liveSessionRef.current + 1
    liveSessionRef.current = sid
    setLiveRunning(true)
    setLivePaused(false)
    scheduleNextLiveFrame(sid, 150)
  }

  const pauseLiveAnalysis = () => {
    liveSessionRef.current += 1
    clearLiveTimer()
    liveAbortRef.current?.abort()
    liveAbortRef.current = null
    liveInFlightRef.current = false
    setLivePaused(true)
  }

  const resumeLiveAnalysis = () => {
    if (!cameraActive) return
    const sid = liveSessionRef.current + 1
    liveSessionRef.current = sid
    setLiveRunning(true)
    setLivePaused(false)
    scheduleNextLiveFrame(sid, 120)
  }

  const saveLiveFrameToHistory = async () => {
    try {
      const blob = await grabVideoBlob()
      const nextGen = inputGenRef.current + 1
      inputGenRef.current = nextGen
      setInputGen(nextGen)
      await runAnalysis(blob, `live_capture_${Date.now()}.jpg`, 'live', nextGen)
      pushToast({
        kind: 'success',
        title: lang === 'ar' ? 'تم حفظ اللقطة في السجل' : 'Frame saved to Scan History',
      })
    } catch (err) {
      setCameraError(err instanceof Error ? err.message : 'Could not save frame')
    }
  }

  const handleModeSwitch = (next: InputMode) => {
    if (next === mode) return
    if (next === 'upload') {
      stopCamera()
    } else if (mode === 'live' && next === 'snapshot') {
      pauseLiveAnalysis()
      setLiveRunning(false)
      setLivePaused(false)
    }
    setError(null)
    setMode(next)
  }

  const currentResult = useMemo(() => {
    if (mode === 'live') return liveResult
    return resultGen === inputGen ? lastResult : null
  }, [mode, liveResult, resultGen, inputGen, lastResult])

  const activeImageSrc = useMemo(() => {
    if (previewUrl) return previewUrl
    if (resultGen === inputGen && lastResult?.original_image_b64) {
      return `data:image/jpeg;base64,${lastResult.original_image_b64}`
    }
    return null
  }, [previewUrl, resultGen, inputGen, lastResult])

  const badge = currentResult ? decisionBadgeInfo(currentResult.decision_status, lang) : null
  const clfConf = currentResult
    ? currentResult.classification_confidence ?? currentResult.confidence ?? null
    : null
  const detConf = currentResult ? currentResult.detection_confidence ?? null : null
  const clfBadge = confidenceBadgeInfo(currentResult?.confidence_level, lang)
  const boxAccent =
    currentResult?.prediction === 'Fertile'
      ? '#34d399'
      : currentResult?.prediction === 'Infertile'
        ? '#ffb65c'
        : '#2dd4bf'

  const tabs: Array<{ id: InputMode; label: string; icon: React.FC<{ className?: string }> }> = [
    { id: 'upload', label: t.scan.modes.upload, icon: ImagePlus },
    { id: 'snapshot', label: t.scan.modes.snapshot, icon: Camera },
    { id: 'live', label: t.scan.modes.live, icon: Video },
  ]

  return (
    <div className="mx-auto max-w-7xl space-y-5 min-w-0">
      {/* Compact Header + Input Mode Tabs */}
      <div className="flex flex-wrap items-center justify-between gap-3">
        <div className="min-w-0">
          <div className="flex flex-wrap items-center gap-2">
            <h2 className="text-xl font-bold tracking-tight sm:text-2xl">{t.scan.title}</h2>
            <span className="inline-flex items-center gap-1 rounded-full bg-[var(--accent-teal)]/15 px-2.5 py-0.5 text-[11px] font-semibold text-[var(--accent-teal)]">
              <Sparkles className="h-3 w-3" />
              {analysisMode.toUpperCase()}
            </span>
          </div>
          <p className="mt-0.5 text-xs sm:text-sm text-[var(--text-secondary)]">{t.scan.subtitle}</p>
        </div>

        <div
          role="tablist"
          aria-label="Scan input mode"
          className="inline-flex rounded-xl border border-[var(--border-subtle)] bg-[var(--bg-surface)] p-1 shadow-sm"
        >
          {tabs.map((tab) => {
            const Icon = tab.icon
            const active = mode === tab.id
            return (
              <button
                key={tab.id}
                type="button"
                role="tab"
                aria-selected={active}
                data-testid={`tab-${tab.id}`}
                onClick={() => handleModeSwitch(tab.id)}
                className={`relative inline-flex items-center gap-1.5 rounded-lg px-3 py-1.5 text-xs font-semibold transition ${
                  active
                    ? 'bg-[var(--accent-teal)] text-slate-950 shadow-sm'
                    : 'text-[var(--text-secondary)] hover:text-[var(--text-primary)]'
                }`}
              >
                <Icon className="h-3.5 w-3.5" />
                <span>{tab.label}</span>
              </button>
            )
          })}
        </div>
      </div>

      {/* Main Unified Workspace Grid */}
      <div className="grid gap-5 lg:grid-cols-[minmax(0,1.25fr)_minmax(340px,0.95fr)] items-start">
        {/* Left: Unified Visual Workspace */}
        <div className="min-w-0 space-y-4 rounded-2xl border border-[var(--border-subtle)] bg-[var(--bg-surface)] p-4 sm:p-5 shadow-sm">
          {mode === 'upload' && (
            <>
              <input
                ref={fileInputRef}
                type="file"
                accept="image/jpeg,image/png,image/jpg"
                className="hidden"
                data-testid="upload-file-input"
                onChange={(e) => handleFileSelect(e.target.files?.[0] ?? null)}
              />

              {!activeImageSrc ? (
                <div
                  data-testid="upload-dropzone"
                  onDragOver={(e) => {
                    e.preventDefault()
                    setDragOver(true)
                  }}
                  onDragLeave={() => setDragOver(false)}
                  onDrop={(e) => {
                    e.preventDefault()
                    setDragOver(false)
                    handleFileSelect(e.dataTransfer.files?.[0] ?? null)
                  }}
                  onClick={() => fileInputRef.current?.click()}
                  className={`flex min-h-[340px] cursor-pointer flex-col items-center justify-center rounded-xl border-2 border-dashed p-8 text-center transition ${
                    dragOver
                      ? 'border-[var(--accent-teal)] bg-[var(--accent-teal)]/10'
                      : 'border-[var(--border-subtle)] bg-[var(--bg-secondary)] hover:border-[var(--accent-teal)]/60'
                  }`}
                >
                  <div className="mb-3 flex h-12 w-12 items-center justify-center rounded-2xl bg-[var(--accent-teal)]/15 text-[var(--accent-teal)]">
                    <ImagePlus className="h-6 w-6" />
                  </div>
                  <p className="text-sm font-semibold">{t.scan.dropzoneTitle}</p>
                  <p className="mt-1 max-w-md text-xs text-[var(--text-secondary)]">{t.scan.dropzoneHint}</p>
                </div>
              ) : (
                <div className="space-y-3">
                  {/* Toolbar */}
                  <div className="flex flex-wrap items-center justify-between gap-2 text-xs">
                    <span
                      dir="ltr"
                      data-testid="selected-filename"
                      className="max-w-[240px] truncate font-mono-tech text-[var(--text-secondary)]"
                    >
                      {sanitizeDisplayName(displayName || lastResult?.file_name)}
                    </span>
                    <div className="flex flex-wrap items-center gap-1.5">
                      {lastResult?.detected && (
                        <button
                          type="button"
                          onClick={() => setShowOverlay((v) => !v)}
                          className="inline-flex items-center gap-1 rounded-lg border border-[var(--border-subtle)] bg-[var(--bg-secondary)] px-2.5 py-1 hover:bg-[var(--bg-elevated)]"
                        >
                          {showOverlay ? <Eye className="h-3.5 w-3.5 text-[var(--accent-teal)]" /> : <EyeOff className="h-3.5 w-3.5" />}
                          <span>{showOverlay ? t.scan.overlay : t.scan.original}</span>
                        </button>
                      )}
                      <button
                        type="button"
                        onClick={() => setZoom((z) => Math.max(0.5, Number((z - 0.25).toFixed(2))))}
                        className="rounded-lg border border-[var(--border-subtle)] bg-[var(--bg-secondary)] p-1.5 hover:bg-[var(--bg-elevated)]"
                        title={t.scan.zoomOut}
                      >
                        <ZoomOut className="h-3.5 w-3.5" />
                      </button>
                      <button
                        type="button"
                        onClick={() => setZoom(1)}
                        className="rounded-lg border border-[var(--border-subtle)] bg-[var(--bg-secondary)] px-2 py-1 text-[11px] hover:bg-[var(--bg-elevated)]"
                      >
                        {Math.round(zoom * 100)}%
                      </button>
                      <button
                        type="button"
                        onClick={() => setZoom((z) => Math.min(2.5, Number((z + 0.25).toFixed(2))))}
                        className="rounded-lg border border-[var(--border-subtle)] bg-[var(--bg-secondary)] p-1.5 hover:bg-[var(--bg-elevated)]"
                        title={t.scan.zoomIn}
                      >
                        <ZoomIn className="h-3.5 w-3.5" />
                      </button>
                      <button
                        type="button"
                        onClick={() => setFullscreen(true)}
                        className="rounded-lg border border-[var(--border-subtle)] bg-[var(--bg-secondary)] p-1.5 hover:bg-[var(--bg-elevated)]"
                        title={t.scan.fullscreen}
                      >
                        <Maximize2 className="h-3.5 w-3.5" />
                      </button>
                    </div>
                  </div>

                  {/* Unified Image Canvas */}
                  <div
                    ref={imageStageRef}
                    data-testid="image-workspace"
                    className="relative flex h-[360px] sm:h-[420px] items-center justify-center overflow-hidden rounded-xl border border-[var(--border-subtle)] bg-[#060a10]"
                  >
                    <AnimatePresence mode="wait">
                      <motion.img
                        key={`img-${inputGen}-${activeImageSrc.slice(-24)}`}
                        src={activeImageSrc}
                        alt={displayName || 'Egg preview'}
                        initial={reduceMotion ? false : { opacity: 0.2, scale: 0.985 }}
                        animate={{ opacity: 1, scale: zoom }}
                        exit={reduceMotion ? undefined : { opacity: 0 }}
                        transition={{ duration: 0.18 }}
                        onLoad={(e) => {
                          const im = e.currentTarget
                          setImgDims({ w: im.naturalWidth, h: im.naturalHeight })
                        }}
                        className="max-h-full max-w-full object-contain select-none"
                      />
                    </AnimatePresence>

                    {showOverlay &&
                      resultGen === inputGen &&
                      lastResult?.detected &&
                      lastResult.box_xyxy &&
                      zoom === 1 && (
                        <BoundingBoxOverlay
                          containerRef={imageStageRef}
                          boxXyxy={lastResult.box_xyxy}
                          mediaWidth={lastResult.image_width || imgDims.w}
                          mediaHeight={lastResult.image_height || imgDims.h}
                          label={lastResult.prediction || (lastResult.classification_status === 'unavailable' ? 'Unclassified' : 'Egg')}
                          confidence={clfConf}
                          accentColor={boxAccent}
                        />
                      )}

                    {busy && !reduceMotion && (
                      <div className="pointer-events-none absolute inset-0 overflow-hidden">
                        <div className="h-12 w-full bg-gradient-to-b from-transparent via-[var(--accent-teal)]/35 to-transparent animate-[scanSweep_1.4s_ease-in-out_infinite]" />
                      </div>
                    )}
                  </div>

                  {/* Action Row */}
                  <div className="flex flex-wrap items-center gap-2.5">
                    <button
                      type="button"
                      data-testid="analyze-btn"
                      disabled={busy || !selectedFile}
                      onClick={() => selectedFile && runAnalysis(selectedFile, selectedFile.name, 'upload', inputGenRef.current)}
                      className="inline-flex flex-1 min-w-[180px] items-center justify-center gap-2 rounded-xl bg-[var(--accent-teal)] px-4 py-2.5 text-sm font-bold text-slate-950 transition hover:brightness-105 active:scale-[0.99] disabled:opacity-50"
                    >
                      {busy ? <RefreshCw className="h-4 w-4 animate-spin" /> : <Sparkles className="h-4 w-4" />}
                      <span>{busy ? t.scan.analyzing : t.scan.analyzeBtn}</span>
                    </button>

                    <button
                      type="button"
                      data-testid="replace-image-btn"
                      onClick={() => fileInputRef.current?.click()}
                      className="inline-flex items-center gap-1.5 rounded-xl border border-[var(--border-subtle)] bg-[var(--bg-secondary)] px-3.5 py-2.5 text-xs font-semibold hover:bg-[var(--bg-elevated)]"
                    >
                      <ImagePlus className="h-3.5 w-3.5" />
                      <span>{t.scan.replace}</span>
                    </button>

                    <button
                      type="button"
                      data-testid="remove-image-btn"
                      onClick={clearSelection}
                      className="inline-flex items-center gap-1.5 rounded-xl border border-[var(--border-subtle)] bg-[var(--bg-secondary)] px-3.5 py-2.5 text-xs font-semibold text-[var(--semantic-error)] hover:bg-[var(--semantic-error)]/10"
                    >
                      <Trash2 className="h-3.5 w-3.5" />
                      <span>{t.scan.remove}</span>
                    </button>
                  </div>
                </div>
              )}
            </>
          )}

          {(mode === 'snapshot' || mode === 'live') && (
            <div className="space-y-3">
              {/* Camera Controls Top Bar */}
              <div className="flex flex-wrap items-center justify-between gap-2">
                <div className="flex flex-wrap items-center gap-2">
                  {!cameraActive ? (
                    <button
                      type="button"
                      data-testid="start-camera-btn"
                      onClick={() => startCamera()}
                      className="inline-flex items-center gap-1.5 rounded-xl bg-[var(--accent-teal)] px-3.5 py-2 text-xs font-bold text-slate-950 transition hover:brightness-105"
                    >
                      <Camera className="h-3.5 w-3.5" />
                      <span>{t.scan.openCamera}</span>
                    </button>
                  ) : (
                    <button
                      type="button"
                      data-testid="stop-camera-btn"
                      onClick={stopCamera}
                      className="inline-flex items-center gap-1.5 rounded-xl border border-[var(--semantic-error)]/50 bg-[var(--semantic-error)]/15 px-3.5 py-2 text-xs font-semibold text-[var(--semantic-error)] hover:bg-[var(--semantic-error)]/25"
                    >
                      <VideoOff className="h-3.5 w-3.5" />
                      <span>{t.scan.stopCamera}</span>
                    </button>
                  )}

                  {mode === 'live' && cameraActive && !liveRunning && (
                    <button
                      type="button"
                      data-testid="start-live-btn"
                      onClick={startLiveAnalysis}
                      className="inline-flex items-center gap-1.5 rounded-xl bg-[var(--accent-amber)] px-3.5 py-2 text-xs font-bold text-slate-950 transition hover:brightness-105"
                    >
                      <Play className="h-3.5 w-3.5" />
                      <span>{t.scan.startLive}</span>
                    </button>
                  )}

                  {mode === 'live' && liveRunning && !livePaused && (
                    <button
                      type="button"
                      data-testid="pause-live-btn"
                      onClick={pauseLiveAnalysis}
                      className="inline-flex items-center gap-1.5 rounded-xl border border-[var(--border-subtle)] bg-[var(--bg-secondary)] px-3.5 py-2 text-xs font-semibold hover:bg-[var(--bg-elevated)]"
                    >
                      <Pause className="h-3.5 w-3.5 text-[var(--accent-amber)]" />
                      <span>{t.scan.pauseLive}</span>
                    </button>
                  )}

                  {mode === 'live' && liveRunning && livePaused && (
                    <button
                      type="button"
                      data-testid="resume-live-btn"
                      onClick={resumeLiveAnalysis}
                      className="inline-flex items-center gap-1.5 rounded-xl bg-[var(--accent-teal)] px-3.5 py-2 text-xs font-bold text-slate-950"
                    >
                      <Play className="h-3.5 w-3.5" />
                      <span>{t.scan.resumeLive}</span>
                    </button>
                  )}

                  {mode === 'live' && cameraActive && (
                    <button
                      type="button"
                      data-testid="save-live-frame-btn"
                      onClick={saveLiveFrameToHistory}
                      className="inline-flex items-center gap-1.5 rounded-xl border border-[var(--border-subtle)] bg-[var(--bg-secondary)] px-3 py-2 text-xs font-semibold hover:bg-[var(--bg-elevated)]"
                    >
                      <Save className="h-3.5 w-3.5 text-[var(--accent-teal)]" />
                      <span>{t.scan.saveSnapshot}</span>
                    </button>
                  )}

                  {mode === 'snapshot' && cameraActive && (
                    <>
                      <button
                        type="button"
                        data-testid="capture-snapshot-btn"
                        disabled={busy}
                        onClick={captureSnapshot}
                        className="inline-flex items-center gap-1.5 rounded-xl bg-[var(--accent-amber)] px-3.5 py-2 text-xs font-bold text-slate-950 disabled:opacity-50"
                      >
                        <Camera className="h-3.5 w-3.5" />
                        <span>{t.scan.captureFrame}</span>
                      </button>
                      <button
                        type="button"
                        disabled={busy}
                        onClick={captureBurst3}
                        className="inline-flex items-center gap-1.5 rounded-xl border border-[var(--border-subtle)] bg-[var(--bg-secondary)] px-3 py-2 text-xs font-semibold hover:bg-[var(--bg-elevated)] disabled:opacity-50"
                      >
                        <Layers className="h-3.5 w-3.5 text-[var(--accent-teal)]" />
                        <span>{lang === 'ar' ? '٣ لقطات' : '3-Frame Burst'}</span>
                      </button>
                    </>
                  )}
                </div>

                <div className="flex items-center gap-2">
                  {cameras.length > 1 && (
                    <select
                      aria-label={t.scan.cameraSelect}
                      value={selectedCameraId}
                      onChange={(e) => {
                        setSelectedCameraId(e.target.value)
                        if (cameraActive) startCamera(e.target.value)
                      }}
                      className="max-w-[160px] rounded-lg border border-[var(--border-subtle)] bg-[var(--bg-secondary)] px-2.5 py-1.5 text-xs"
                    >
                      {cameras.map((cam, idx) => (
                        <option key={cam.deviceId || idx} value={cam.deviceId}>
                          {cam.label || `Camera ${idx + 1}`}
                        </option>
                      ))}
                    </select>
                  )}
                  <button
                    type="button"
                    onClick={() => setMirrored((v) => !v)}
                    className={`inline-flex items-center gap-1 rounded-lg border px-2.5 py-1.5 text-xs ${
                      mirrored
                        ? 'border-[var(--accent-teal)] bg-[var(--accent-teal)]/15 text-[var(--accent-teal)]'
                        : 'border-[var(--border-subtle)] bg-[var(--bg-secondary)] text-[var(--text-secondary)]'
                    }`}
                  >
                    <FlipHorizontal2 className="h-3.5 w-3.5" />
                    <span>{t.scan.mirrorCamera}</span>
                  </button>
                </div>
              </div>

              {cameraError && (
                <div
                  data-testid="camera-error"
                  className="flex items-start gap-2 rounded-xl border border-[var(--semantic-error)]/40 bg-[var(--semantic-error)]/10 p-3 text-xs text-[var(--semantic-error)]"
                >
                  <AlertTriangle className="mt-0.5 h-4 w-4 shrink-0" />
                  <span>{cameraError}</span>
                </div>
              )}

              {/* Video Stage */}
              <div
                ref={liveStageRef}
                data-testid="camera-workspace"
                className="relative flex h-[360px] sm:h-[420px] items-center justify-center overflow-hidden rounded-xl border border-[var(--border-subtle)] bg-[#060a10]"
              >
                <video
                  ref={videoRef}
                  autoPlay
                  playsInline
                  muted
                  data-testid="camera-video"
                  onLoadedMetadata={(e) => {
                    const v = e.currentTarget
                    setVideoDims({ w: v.videoWidth, h: v.videoHeight })
                  }}
                  className={`h-full w-full object-contain ${mirrored ? 'scale-x-[-1]' : ''} ${
                    cameraActive ? 'block' : 'hidden'
                  }`}
                />

                {!cameraActive && (
                  <div className="flex flex-col items-center justify-center p-6 text-center">
                    <div className="mb-3 flex h-12 w-12 items-center justify-center rounded-2xl bg-[var(--bg-elevated)] text-[var(--text-secondary)]">
                      <Video className="h-6 w-6" />
                    </div>
                    <p className="text-sm font-semibold">
                      {mode === 'live' ? t.scan.modes.live : t.scan.modes.snapshot}
                    </p>
                    <p className="mt-1 max-w-sm text-xs text-[var(--text-secondary)]">
                      {mode === 'live' ? t.scan.modes.liveDesc : t.scan.modes.snapshotDesc}
                    </p>
                  </div>
                )}

                {cameraActive && showCameraGuide && (
                  <div className="pointer-events-none absolute inset-0 flex items-center justify-center">
                    <div className="h-44 w-32 rounded-full border border-dashed border-[var(--accent-teal)]/50" />
                  </div>
                )}

                {mode === 'live' &&
                  cameraActive &&
                  liveResult?.detected &&
                  liveResult.box_xyxy && (
                    <BoundingBoxOverlay
                      containerRef={liveStageRef}
                      boxXyxy={liveResult.box_xyxy}
                      mediaWidth={liveResult.image_width || videoDims.w}
                      mediaHeight={liveResult.image_height || videoDims.h}
                      label={liveResult.prediction || 'Egg'}
                      confidence={liveResult.classification_confidence ?? liveResult.confidence}
                      mirrored={mirrored}
                      accentColor={boxAccent}
                    />
                  )}

                {/* Live HUD Badge */}
                {mode === 'live' && cameraActive && (
                  <div
                    dir="ltr"
                    className="absolute top-3 left-3 flex flex-wrap items-center gap-2 rounded-full bg-slate-950/80 px-3 py-1 text-[11px] font-medium text-slate-100 backdrop-blur-sm"
                  >
                    <span
                      className={`h-2 w-2 rounded-full ${
                        liveRunning && !livePaused
                          ? 'bg-emerald-400 animate-pulse'
                          : livePaused
                            ? 'bg-amber-400'
                            : 'bg-slate-400'
                      }`}
                    />
                    <span>
                      {liveRunning && !livePaused
                        ? t.scan.liveActive
                        : livePaused
                          ? t.scan.livePaused
                          : t.scan.livePreviewOnly}
                    </span>
                    {liveFps != null && liveRunning && !livePaused && (
                      <span className="font-mono-tech text-[var(--accent-teal)]">• {liveFps} FPS</span>
                    )}
                    {liveLatencyMs != null && liveRunning && !livePaused && (
                      <span className="font-mono-tech text-slate-300">• {liveLatencyMs} ms</span>
                    )}
                  </div>
                )}
              </div>

              {mode === 'snapshot' && activeImageSrc && (
                <div className="flex items-center justify-between rounded-xl border border-[var(--border-subtle)] bg-[var(--bg-secondary)] px-3 py-2 text-xs">
                  <span className="truncate font-mono-tech text-[var(--text-secondary)]">
                    {sanitizeDisplayName(displayName)}
                  </span>
                  <button
                    type="button"
                    onClick={() => setShowCameraGuide((v) => !v)}
                    className="text-[11px] text-[var(--accent-teal)] hover:underline"
                  >
                    {showCameraGuide ? (lang === 'ar' ? 'إخفاء الدليل' : 'Hide guide') : (lang === 'ar' ? 'إظهار الدليل' : 'Show guide')}
                  </button>
                </div>
              )}
            </div>
          )}

          {/* Optional Single-Egg Metadata */}
          <div className="border-t border-[var(--border-subtle)] pt-3">
            <button
              type="button"
              onClick={() => setShowMetadata((v) => !v)}
              className="flex w-full items-center justify-between text-xs font-semibold text-[var(--text-secondary)] hover:text-[var(--text-primary)]"
            >
              <span>{lang === 'ar' ? 'بيانات البيضة الاختيارية (العمر / المصدر / التخزين)' : 'Optional Egg Metadata (Day / Source / Storage)'}</span>
              {showMetadata ? <ChevronUp className="h-4 w-4" /> : <ChevronDown className="h-4 w-4" />}
            </button>
            {showMetadata && (
              <div className="mt-3 grid gap-2.5 sm:grid-cols-2 lg:grid-cols-3 text-xs">
                <select
                  value={eggSource}
                  onChange={(e) => setEggSource(e.target.value as EggMetadata['egg_source'])}
                  className="rounded-lg border border-[var(--border-subtle)] bg-[var(--bg-secondary)] px-2.5 py-2"
                >
                  <option value="unknown">{lang === 'ar' ? 'المصدر: غير محدد' : 'Source: Unknown'}</option>
                  <option value="hatching_egg">{lang === 'ar' ? 'بيض تفريخ' : 'Hatching Egg'}</option>
                  <option value="table_egg">{lang === 'ar' ? 'بيض مائدة' : 'Table Egg'}</option>
                </select>
                <select
                  value={incubationStatus}
                  onChange={(e) => setIncubationStatus(e.target.value as EggMetadata['incubation_status'])}
                  className="rounded-lg border border-[var(--border-subtle)] bg-[var(--bg-secondary)] px-2.5 py-2"
                >
                  <option value="unknown">{lang === 'ar' ? 'التحضين: غير محدد' : 'Incubation: Unknown'}</option>
                  <option value="incubated">{lang === 'ar' ? 'محضّنة' : 'Incubated'}</option>
                  <option value="not_incubated">{lang === 'ar' ? 'غير محضّنة' : 'Not Incubated'}</option>
                </select>
                <input
                  type="number"
                  min={0}
                  max={30}
                  value={incubationDay}
                  onChange={(e) => setIncubationDay(e.target.value)}
                  placeholder={lang === 'ar' ? 'يوم التحضين (0-30)' : 'Incubation day (0-30)'}
                  className="rounded-lg border border-[var(--border-subtle)] bg-[var(--bg-secondary)] px-2.5 py-2"
                />
                <select
                  value={storageCondition}
                  onChange={(e) => setStorageCondition(e.target.value as EggMetadata['storage_condition'])}
                  className="rounded-lg border border-[var(--border-subtle)] bg-[var(--bg-secondary)] px-2.5 py-2"
                >
                  <option value="unknown">{lang === 'ar' ? 'التخزين: غير محدد' : 'Storage: Unknown'}</option>
                  <option value="incubator">{lang === 'ar' ? 'حاضنة' : 'Incubator'}</option>
                  <option value="room_temp">{lang === 'ar' ? 'حرارة الغرفة' : 'Room Temp'}</option>
                  <option value="refrigerated">{lang === 'ar' ? 'مبردة / ثلاجة' : 'Refrigerated'}</option>
                </select>
                <select
                  value={shellColor}
                  onChange={(e) => setShellColor(e.target.value as EggMetadata['shell_color'])}
                  className="rounded-lg border border-[var(--border-subtle)] bg-[var(--bg-secondary)] px-2.5 py-2"
                >
                  <option value="unknown">{lang === 'ar' ? 'لون القشرة: غير محدد' : 'Shell: Unknown'}</option>
                  <option value="white">{lang === 'ar' ? 'أبيض' : 'White'}</option>
                  <option value="brown">{lang === 'ar' ? 'بني' : 'Brown'}</option>
                  <option value="tinted">{lang === 'ar' ? 'ملوّن' : 'Tinted'}</option>
                </select>
                <input
                  type="text"
                  value={notes}
                  onChange={(e) => setNotes(e.target.value)}
                  placeholder={lang === 'ar' ? 'ملاحظات إضافية' : 'Notes'}
                  className="rounded-lg border border-[var(--border-subtle)] bg-[var(--bg-secondary)] px-2.5 py-2"
                />
              </div>
            )}
          </div>
        </div>

        {/* Right: Readable Result Panel */}
        <div className="min-w-0 space-y-4 rounded-2xl border border-[var(--border-subtle)] bg-[var(--bg-surface)] p-4 sm:p-5 shadow-sm">
          {error && (
            <div className="flex items-start gap-2 rounded-xl border border-[var(--semantic-error)]/40 bg-[var(--semantic-error)]/10 p-3 text-xs text-[var(--semantic-error)]">
              <AlertTriangle className="mt-0.5 h-4 w-4 shrink-0" />
              <span>{error}</span>
            </div>
          )}

          {!currentResult ? (
            <div
              data-testid="empty-result-panel"
              className="flex min-h-[320px] flex-col items-center justify-center rounded-xl border border-dashed border-[var(--border-subtle)] bg-[var(--bg-secondary)]/50 p-8 text-center"
            >
              <Activity className="mb-3 h-8 w-8 text-[var(--accent-teal)] opacity-75" />
              <p className="text-sm font-semibold">
                {busy ? t.scan.analyzing : (lang === 'ar' ? 'جاهز للتحليل' : 'Ready for Two-Stage Analysis')}
              </p>
              <p className="mt-1.5 max-w-xs text-xs text-[var(--text-secondary)]">
                {lang === 'ar'
                  ? 'ارفع صورة أو التقط لقطة أو شغّل الكاميرا المباشرة لعرض ثقة الكشف وثقة التصنيف بشكل منفصل.'
                  : 'Upload an image, capture a snapshot, or start Live Camera to inspect separate detection and classification confidences.'}
              </p>
            </div>
          ) : (
            <AnimatePresence mode="wait">
              <motion.div
                key={`res-${currentResult.scan_id || 'live'}-${currentResult.detected}-${currentResult.prediction}`}
                initial={reduceMotion ? false : { opacity: 0, y: 6 }}
                animate={{ opacity: 1, y: 0 }}
                exit={reduceMotion ? undefined : { opacity: 0 }}
                transition={{ duration: 0.16 }}
                className="space-y-4"
                data-testid="result-panel"
              >
                {/* Status + Prediction Header */}
                <div className="flex flex-wrap items-start justify-between gap-2">
                  <div>
                    <div className="text-[11px] font-semibold uppercase tracking-wider text-[var(--text-secondary)]">
                      {lang === 'ar' ? 'نتيجة التصنيف (EfficientNet-B0)' : 'Fertility Classification (EfficientNet-B0)'}
                    </div>
                    <div
                      data-testid="prediction-label"
                      className="mt-1 text-2xl font-bold tracking-tight"
                    >
                      {!currentResult.detected
                        ? t.scan.noEggDetected
                        : currentResult.classification_status === 'unavailable'
                          ? t.scan.classificationUnavailable
                          : currentResult.prediction === 'Fertile'
                            ? t.scan.fertile
                            : currentResult.prediction === 'Infertile'
                              ? t.scan.infertile
                              : '—'}
                    </div>
                  </div>
                  {badge && (
                    <span className={`rounded-full px-3 py-1 text-xs font-semibold ${badge.cls}`}>
                      {badge.label}
                    </span>
                  )}
                </div>

                {currentResult.mock && (
                  <div className="rounded-xl border border-[var(--semantic-warning)]/40 bg-[var(--semantic-warning)]/10 p-2.5 text-xs text-[var(--semantic-warning)]">
                    {t.scan.mockNotice}
                  </div>
                )}

                {currentResult.detected && currentResult.classification_status === 'unavailable' && (
                  <div className="rounded-xl border border-[var(--semantic-error)]/40 bg-[var(--semantic-error)]/10 p-3 text-xs text-[var(--semantic-error)]">
                    {t.scan.classificationUnavailableBody}
                  </div>
                )}

                {/* Two Separate Confidence Bars */}
                <div className="space-y-3 rounded-xl border border-[var(--border-subtle)] bg-[var(--bg-secondary)] p-3.5">
                  {/* Classification Confidence */}
                  <div data-testid="classification-confidence-block">
                    <div className="flex items-center justify-between text-xs">
                      <span className="font-medium text-[var(--text-primary)]">
                        {t.scan.classificationConfidence}
                      </span>
                      <span
                        data-testid="classification-confidence-value"
                        className="font-mono-tech font-bold tabular-nums text-[var(--accent-teal)]"
                      >
                        {clfConf != null ? formatPctClean(clfConf) : '—'}
                      </span>
                    </div>
                    <div className="mt-1.5 h-2 w-full overflow-hidden rounded-full bg-[var(--bg-elevated)]">
                      <div
                        className="h-full rounded-full transition-all duration-300"
                        style={{
                          width: `${clfConf != null ? Math.round(clfConf * 100) : 0}%`,
                          backgroundColor:
                            currentResult.prediction === 'Fertile' ? 'var(--semantic-success)' : 'var(--accent-amber)',
                        }}
                      />
                    </div>
                    {clfConf != null && (
                      <div className="mt-1 text-[11px] text-[var(--text-secondary)]">{clfBadge.label}</div>
                    )}
                  </div>

                  {/* Detection Confidence */}
                  <div data-testid="detection-confidence-block" className="border-t border-[var(--border-subtle)] pt-2.5">
                    <div className="flex items-center justify-between text-xs">
                      <span className="font-medium text-[var(--text-secondary)]">
                        {t.scan.detectionConfidence}
                      </span>
                      <span
                        data-testid="detection-confidence-value"
                        className="font-mono-tech font-semibold tabular-nums text-[var(--text-primary)]"
                      >
                        {detConf != null ? formatPctClean(detConf) : '—'}
                      </span>
                    </div>
                    <div className="mt-1.5 h-1.5 w-full overflow-hidden rounded-full bg-[var(--bg-elevated)]">
                      <div
                        className="h-full rounded-full bg-[var(--accent-teal)] transition-all duration-300"
                        style={{ width: `${detConf != null ? Math.round(detConf * 100) : 0}%` }}
                      />
                    </div>
                  </div>
                </div>

                {/* Image Quality Summary */}
                {currentResult.image_quality && (
                  <div className="flex items-center justify-between rounded-xl border border-[var(--border-subtle)] bg-[var(--bg-secondary)] px-3.5 py-2.5 text-xs">
                    <span className="text-[var(--text-secondary)]">
                      {lang === 'ar' ? 'جودة الصورة' : 'Image Quality'}
                    </span>
                    <span className="inline-flex items-center gap-1.5 font-semibold">
                      {currentResult.image_quality.status === 'good' ? (
                        <CheckCircle2 className="h-3.5 w-3.5 text-[var(--semantic-success)]" />
                      ) : (
                        <AlertTriangle className="h-3.5 w-3.5 text-[var(--semantic-warning)]" />
                      )}
                      {currentResult.image_quality.status.toUpperCase()}
                    </span>
                  </div>
                )}

                {/* Concise Summary Message & Scientific Notice */}
                <p className="text-xs leading-relaxed text-[var(--text-secondary)]">{currentResult.message}</p>

                {currentResult.warning_reasons && currentResult.warning_reasons.length > 0 && (
                  <div className="space-y-1 rounded-xl border border-[var(--border-subtle)] bg-[var(--bg-secondary)] p-3 text-[11px] text-[var(--text-secondary)]">
                    {currentResult.warning_reasons.slice(0, 3).map((w) => (
                      <div key={w} className="flex items-start gap-1.5">
                        <AlertTriangle className="mt-0.5 h-3 w-3 shrink-0 text-[var(--semantic-warning)]" />
                        <span>{translateWarningCode(w, lang)}</span>
                      </div>
                    ))}
                  </div>
                )}

                {/* Explain with AI Action */}
                {lastResult && mode !== 'live' && (
                  <button
                    type="button"
                    data-testid="explain-ai-btn"
                    onClick={() => explainScanWithAi(lastResult)}
                    className="inline-flex w-full items-center justify-center gap-2 rounded-xl border border-[var(--accent-teal)]/40 bg-[var(--accent-teal)]/12 px-4 py-2.5 text-xs font-bold text-[var(--accent-teal)] transition hover:bg-[var(--accent-teal)]/20"
                  >
                    <Bot className="h-4 w-4" />
                    <span>{t.scan.explainWithAi}</span>
                  </button>
                )}

                {/* Collapsible Technical Details */}
                <div className="border-t border-[var(--border-subtle)] pt-3">
                  <button
                    type="button"
                    onClick={() => setShowTechnical((v) => !v)}
                    className="flex w-full items-center justify-between text-xs font-semibold text-[var(--text-secondary)] hover:text-[var(--text-primary)]"
                  >
                    <span>{t.scan.technicalDetails}</span>
                    {showTechnical ? <ChevronUp className="h-4 w-4" /> : <ChevronDown className="h-4 w-4" />}
                  </button>

                  {showTechnical && (
                    <div dir="ltr" className="mt-2.5 space-y-1.5 rounded-xl bg-[var(--bg-secondary)] p-3 font-mono-tech text-[11px] text-[var(--text-secondary)]">
                      <div>Detector: {currentResult.detector_version || currentResult.model_version || '—'}</div>
                      <div>Classifier: {currentResult.classifier_version || '—'}</div>
                      <div>
                        Latency: {currentResult.inference_ms} ms
                        {currentResult.detector_ms != null ? ` (det ${currentResult.detector_ms} ms` : ''}
                        {currentResult.classifier_ms != null ? ` + clf ${currentResult.classifier_ms} ms)` : ''}
                      </div>
                      {currentResult.classifier_probabilities && (
                        <div>
                          Probs:{' '}
                          {Object.entries(currentResult.classifier_probabilities)
                            .map(([k, v]) => `${k}=${(v * 100).toFixed(1)}%`)
                            .join(', ')}
                        </div>
                      )}
                      {currentResult.box_xyxy && <div>Box XYXY: [{currentResult.box_xyxy.join(', ')}]</div>}
                      <div>
                        Dimensions: {currentResult.image_width}×{currentResult.image_height}
                      </div>
                    </div>
                  )}
                </div>
              </motion.div>
            </AnimatePresence>
          )}
        </div>
      </div>

      {/* Fullscreen Lightbox */}
      {fullscreen && activeImageSrc && (
        <div
          className="fixed inset-0 z-50 flex items-center justify-center bg-black/90 p-4"
          onClick={() => setFullscreen(false)}
        >
          <button
            type="button"
            onClick={() => setFullscreen(false)}
            className="absolute top-4 right-4 rounded-full bg-slate-800 p-2 text-white hover:bg-slate-700"
          >
            <X className="h-5 w-5" />
          </button>
          <img
            src={
              showOverlay && resultGen === inputGen && lastResult?.annotated_image_b64
                ? `data:image/jpeg;base64,${lastResult.annotated_image_b64}`
                : activeImageSrc
            }
            alt={displayName}
            className="max-h-[90vh] max-w-[92vw] object-contain"
          />
        </div>
      )}
    </div>
  )
}
