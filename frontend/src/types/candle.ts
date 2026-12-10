export type WorkspaceId =
  | 'overview'
  | 'scan'
  | 'assistant'
  | 'history'
  | 'analytics'
  | 'model'
  | 'settings'

export type ThemeMode = 'dark' | 'light'
export type Language = 'en' | 'ar'

export type AnalysisMode = 'flexible' | 'scientific' | 'debug'
export type ConfidenceLevel = 'high' | 'moderate' | 'low' | 'none'

export type DecisionStatus =
  | 'fertile_prediction'
  | 'infertile_prediction'
  | 'inconclusive'
  | 'poor_image_quality'
  | 'no_egg_detected'
  | 'unsupported_conditions'
  | 'unverified_mapping'
  | 'classification_unavailable'

export interface EggMetadata {
  egg_source?: 'table_egg' | 'hatching_egg' | 'unknown'
  incubation_status?: 'incubated' | 'not_incubated' | 'unknown'
  incubation_day?: number | null
  storage_condition?: 'refrigerated' | 'room_temp' | 'incubator' | 'unknown'
  shell_color?: 'white' | 'brown' | 'tinted' | 'unknown'
  notes?: string | null
}

export interface MultiframeFrameResult {
  frame_index: number
  detected: boolean
  raw_class_id?: number | null
  provisional_prediction?: string | null
  confidence?: number | null
  image_quality_status?: string | null
  quality_issues?: string[]
}

export interface MultiframeSummary {
  frame_count: number
  detected_frames: number
  agreement_ratio: number
  stable: boolean
  contradictory?: boolean
  consistent_raw_class_id?: number | null
  majority_class_id?: number | null
  majority_prediction?: string | null
  mean_confidence?: number | null
  best_frame_index?: number
  frame_results: MultiframeFrameResult[]
}

export interface HealthResponse {
  status: string
  mode: 'mock' | 'model'
  model_loaded: boolean
  detector_loaded?: boolean
  classifier_loaded?: boolean
  knowledge_chunks: number
  gemini_key: boolean
  retrieval_mode: string
  dataset_profile_ready: boolean
  weights_sha256?: string | null
  model_version?: string | null
  detector_version?: string | null
  classifier_version?: string | null
  detector_sha256?: string | null
  classifier_sha256?: string | null
  classifier_error?: string | null
}

export interface ImageQuality {
  status: 'good' | 'warning' | 'poor'
  suitable_for_candling: boolean
  width: number
  height: number
  brightness_mean: number
  contrast_std: number
  blur_laplacian_var: number
  dark_fraction: number
  overexposed_fraction: number
  underexposed_fraction: number
  roi_checked?: boolean
  roi_overexposed_fraction?: number | null
  roi_saturated_fraction?: number | null
  roi_underexposed_fraction?: number | null
  roi_contrast_std?: number | null
  roi_blur_laplacian_var?: number | null
  bbox_area_ratio?: number | null
  partial_visibility?: boolean
  background_interference_fraction?: number | null
  issues: string[]
  recommendations?: string[]
}

export interface PredictResponse {
  detected: boolean
  prediction: 'Fertile' | 'Infertile' | null
  confidence: number | null
  detection_confidence?: number | null
  classification_confidence?: number | null
  classifier_class_id?: number | null
  classifier_probabilities?: Record<string, number> | null
  classification_status?: string | null
  classification_error?: string | null
  detector_version?: string | null
  detector_sha256?: string | null
  classifier_version?: string | null
  classifier_sha256?: string | null
  detector_ms?: number | null
  classifier_ms?: number | null
  input_mode?: string | null
  confidence_level?: ConfidenceLevel | string | null
  analysis_mode?: AnalysisMode | string | null
  image_valid?: boolean
  detection_threshold?: number | null
  scientifically_verified?: boolean
  quality_status?: string | null
  quality_warnings?: string[]
  detections?: Record<string, any>[]
  secondary_candidates?: Record<string, any>[]
  detected_count?: number
  debug_telemetry?: Record<string, any> | null
  box_xyxy: number[] | null
  image_width: number
  image_height: number
  inference_ms: number
  mock: boolean
  message: string
  annotated_image_b64: string
  scan_id?: string | null
  model_identifier?: string | null
  model_sha256?: string | null
  model_version?: string | null
  class_mapping_used?: Record<string, string> | null
  scan_timestamp?: string | null
  image_quality_status?: 'good' | 'warning' | 'poor' | null
  image_quality?: ImageQuality | null
  raw_class_id?: number | null
  mapping_verified?: boolean
  mapping_warning?: string | null
  provisional_prediction?: string | null
  checkpoint_label?: string | null
  decision_status?: DecisionStatus | string | null
  decision_accepted?: boolean
  acceptance_threshold?: number
  warning_reasons?: string[]
  recommendations?: string[]
  egg_metadata?: EggMetadata | null
  multiframe?: MultiframeSummary | null
}

export interface ScanRecord extends PredictResponse {
  scan_id: string
  scan_timestamp: string
  original_image_b64: string
  file_name: string
  source_mode: 'upload' | 'snapshot' | 'live' | 'multiframe'
}

export interface ScanContext {
  detected: boolean
  prediction?: string | null
  confidence?: number | null
  detection_confidence?: number | null
  classification_confidence?: number | null
  classifier_class_id?: number | null
  classifier_probabilities?: Record<string, number> | null
  classification_status?: string | null
  classification_error?: string | null
  detector_version?: string | null
  detector_sha256?: string | null
  classifier_version?: string | null
  classifier_sha256?: string | null
  detector_ms?: number | null
  classifier_ms?: number | null
  input_mode?: string | null
  confidence_level?: string | null
  analysis_mode?: string | null
  scientifically_verified?: boolean | null
  quality_status?: string | null
  quality_warnings?: string[]
  detected_count?: number | null
  scan_id?: string | null
  mock?: boolean | null
  box_xyxy?: number[] | null
  image_width?: number | null
  image_height?: number | null
  inference_ms?: number | null
  model_identifier?: string | null
  model_sha256?: string | null
  model_version?: string | null
  class_mapping_used?: Record<string, string> | null
  scan_timestamp?: string | null
  image_quality_status?: string | null
  image_quality?: ImageQuality | null
  raw_class_id?: number | null
  mapping_verified?: boolean | null
  mapping_warning?: string | null
  provisional_prediction?: string | null
  checkpoint_label?: string | null
  decision_status?: string | null
  decision_accepted?: boolean | null
  acceptance_threshold?: number | null
  warning_reasons?: string[]
  recommendations?: string[]
  egg_metadata?: EggMetadata | null
  multiframe?: MultiframeSummary | null
}

export interface StructuredSource {
  index: number
  source_id?: string | null
  title: string
  source: string
  source_type: string
  topic?: string | null
  chunk_id?: string | null
  authors?: string | null
  year?: number | string | null
  page?: number | null
  doi_or_url?: string | null
}

export interface ChatTurn {
  role: 'user' | 'assistant'
  content: string
}

export interface ChatMessage extends ChatTurn {
  id: string
  timestamp: string
  sources?: string[]
  structured_sources?: StructuredSource[]
  intent?: string | null
  provider_status?: string | null
  retrieval_mode?: string | null
  warnings?: string[]
  rag_ready?: boolean
  response_time_ms?: number | null
  follow_up_suggestions?: string[]
  technical_details?: Record<string, any> | null
  error?: boolean
}

export interface ChatResponse {
  answer: string
  sources: string[]
  rag_ready: boolean
  intent?: string | null
  scan_id?: string | null
  provider_status?: string | null
  retrieval_mode?: string | null
  warnings?: string[]
  structured_sources?: StructuredSource[]
  response_time_ms?: number | null
  follow_up_suggestions?: string[]
  technical_details?: Record<string, any> | null
}

export interface ModelInfoPayload {
  model: Record<string, any>
  training: Record<string, any>
  metrics: Record<string, any>
  limitations: { supported_task: string; limitations: string[] }
  rag: { chunks: number; retrieval_mode: string; embedding_model: string }
}

export interface DatasetInfoPayload {
  summary: Record<string, any>
  splits: Record<string, any>
  class_distribution: Record<string, any>
  sources: Record<string, any>
  cleaning_report: Record<string, any>
  quality: Record<string, any>
}

export interface ToastItem {
  id: string
  kind: 'success' | 'warning' | 'error' | 'info'
  title: string
  detail?: string
}
