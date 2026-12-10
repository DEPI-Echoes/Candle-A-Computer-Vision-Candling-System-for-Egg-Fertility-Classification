import type {
  ChatResponse,
  ChatTurn,
  DatasetInfoPayload,
  EggMetadata,
  HealthResponse,
  ModelInfoPayload,
  PredictResponse,
  ScanContext,
} from '../types/candle'

const API_BASE = ''

async function requestJson<T>(url: string, init?: RequestInit): Promise<T> {
  const res = await fetch(`${API_BASE}${url}`, init)
  if (!res.ok) {
    let detail = `HTTP ${res.status}`
    try {
      const payload = await res.json()
      if (payload?.detail) detail = String(payload.detail)
    } catch {
      const text = await res.text().catch(() => '')
      if (text) detail = text
    }
    throw new Error(detail)
  }
  return res.json() as Promise<T>
}

function appendMetadata(fd: FormData, meta?: EggMetadata | null) {
  if (!meta) return
  if (meta.egg_source) fd.append('egg_source', meta.egg_source)
  if (meta.incubation_status) fd.append('incubation_status', meta.incubation_status)
  if (meta.incubation_day != null && !Number.isNaN(meta.incubation_day)) {
    fd.append('incubation_day', String(meta.incubation_day))
  }
  if (meta.storage_condition) fd.append('storage_condition', meta.storage_condition)
  if (meta.shell_color) fd.append('shell_color', meta.shell_color)
  if (meta.notes) fd.append('notes', meta.notes)
}

export const candleApi = {
  health(): Promise<HealthResponse> {
    return requestJson<HealthResponse>('/health')
  },

  predict(
    file: File | Blob,
    fileName = 'egg.jpg',
    metadata?: EggMetadata | null,
    options?: {
      analysisMode?: string
      confThreshold?: number
      includeAnnotated?: boolean
      inputMode?: string
      signal?: AbortSignal
    },
  ): Promise<PredictResponse> {
    const fd = new FormData()
    fd.append('file', file, fileName)
    appendMetadata(fd, metadata)
    if (options?.analysisMode) fd.append('analysis_mode', options.analysisMode)
    if (options?.confThreshold != null) fd.append('conf_threshold', String(options.confThreshold))
    if (options?.includeAnnotated !== undefined) {
      fd.append('include_annotated', String(options.includeAnnotated))
    }
    if (options?.inputMode) fd.append('input_mode', options.inputMode)
    return requestJson<PredictResponse>('/predict', {
      method: 'POST',
      body: fd,
      signal: options?.signal,
    })
  },

  predictMultiframe(
    files: Blob[],
    metadata?: EggMetadata | null,
    options?: { analysisMode?: string; confThreshold?: number; signal?: AbortSignal },
  ): Promise<PredictResponse> {
    const fd = new FormData()
    files.forEach((f, idx) => fd.append('files', f, `frame_${idx}.jpg`))
    appendMetadata(fd, metadata)
    if (options?.analysisMode) fd.append('analysis_mode', options.analysisMode)
    if (options?.confThreshold != null) fd.append('conf_threshold', String(options.confThreshold))
    return requestJson<PredictResponse>('/predict/multiframe', {
      method: 'POST',
      body: fd,
      signal: options?.signal,
    })
  },

  chat(
    params: {
      message: string
      history: ChatTurn[]
      last_scan: ScanContext | null
      session_id: string
      scan_history: ScanContext[]
    },
    signal?: AbortSignal,
  ): Promise<ChatResponse> {
    return requestJson<ChatResponse>('/chat', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(params),
      signal,
    })
  },

  resetChat(session_id: string): Promise<{ status: string; session_id: string }> {
    return requestJson('/api/chat/reset', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ session_id }),
    })
  },

  modelInfo(): Promise<ModelInfoPayload> {
    return requestJson<ModelInfoPayload>('/api/model-info')
  },

  datasetInfo(): Promise<DatasetInfoPayload> {
    return requestJson<DatasetInfoPayload>('/api/dataset-info')
  },
}
