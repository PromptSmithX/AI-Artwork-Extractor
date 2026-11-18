/**
 * Shared types — mirror of server_reference/schemas.py and docs/API_CONTRACT.md.
 * Owned by the coordinator. Workers: ask before changing (orca orchestration ask).
 */

export type Mode = 'text' | 'box' | 'text_box'

export type Scope = 'entire_patch' | 'inner_artwork' | 'individual_decoration' | 'unknown'

export type ScopePreference = 'auto' | 'entire_patch' | 'inner_artwork' | 'individual_decoration'

export interface PromptSuggestion {
  target_description: string
  scope: Scope
  /** Short ENGLISH noun phrase for SAM 3. */
  sam_prompt: string
  alternative_prompts: string[]
  location_hint: string
  needs_clarification: boolean
  clarification_question: string
  reason: string
  /** [x1, y1, x2, y2] relative to image 0..1000. */
  artwork_box?: [number, number, number, number] | number[] | null
}

export interface HealthResponse {
  status: string
  gpu: string | null
  sam3_loaded: boolean
  qwen_loaded: boolean
  prompt_assistant_available: boolean
  busy: boolean
  matting_enabled?: boolean
  matting_loaded?: boolean
  dewarp_available?: boolean
}

export type ExportProfile = 'lean' | 'full'

export type CandidateFileKey = 'mask' | 'overlay' | 'cutout' | 'cutout_crop'

export interface CandidateMeta {
  id: number
  score: number
  /** [x1, y1, x2, y2] in original image pixels. */
  bbox_xyxy_px: [number, number, number, number]
  mask_area_px: number
  /** [x0, y0, x1, y1) of cutout_crop in original pixels (exclusive end); null if mask empty. */
  crop_box_xyxy_px?: [number, number, number, number] | null
  /** Relative file names inside result/ (cutout_crop absent when mask empty). */
  files: Partial<Record<CandidateFileKey, string>>
  rank_score?: number | null
  sources?: string[] | null
  inside_box_ratio?: number | null
  box_fill_ratio?: number | null
}

export interface AutoSegmentMetadata {
  prompts: string[]
  artwork_box?: [number, number, number, number] | number[] | null
  box_cxcywh_norm?: [number, number, number, number] | number[] | null
  scope?: string | null
}

export interface SegmentMetadata {
  prompt: string
  mode: Mode | 'auto'
  /** Normalized [cx, cy, w, h] as sent, or null for text mode. */
  bbox_input: [number, number, number, number] | null
  /** [width, height] */
  image_size: [number, number]
  confidence_threshold: number
  crop_padding_px: number
  export_profile?: ExportProfile
  /** Max side of overlay previews in lean profile; null = full resolution. */
  overlay_max_side?: number | null
  elapsed_ms: number
  num_candidates: number
  num_candidates_total?: number | null
  candidates: CandidateMeta[]
  auto?: AutoSegmentMetadata | Record<string, unknown> | null
}

/** One candidate after ZIP parsing: object URLs + blobs for download. */
export interface CandidateAssets {
  meta: CandidateMeta
  urls: Partial<Record<CandidateFileKey, string>>
  blobs: Partial<Record<CandidateFileKey, Blob>>
}

export interface SegmentResult {
  metadata: SegmentMetadata
  candidates: CandidateAssets[]
  /** Raw ZIP for "download all". */
  zipBlob: Blob
  /** Revoke every object URL created for this result. */
  dispose: () => void
}

export interface SegmentRequest {
  image: Blob
  filename: string
  mode: Mode
  /** Required for text / text_box. */
  prompt?: string
  /** Normalized [cx, cy, w, h]; required for box / text_box. */
  bbox?: [number, number, number, number]
  confidenceThreshold?: number
  /** Default 'lean' (server default). */
  exportProfile?: ExportProfile
}

export interface SegmentAutoRequest {
  image: Blob
  filename: string
  prompts: string[]
  /** Optional [x1, y1, x2, y2] relative to image 0..1000. */
  artworkBox?: [number, number, number, number] | number[] | null
  confidenceThreshold?: number
  /** Default 'lean' (server default). */
  exportProfile?: ExportProfile
  scope?: string
}

export interface SuggestRequest {
  image: Blob
  filename: string
  userRequest: string
  scopePreference: ScopePreference
}

export interface ConnectionConfig {
  baseUrl: string
  token: string
  timeoutMs: number
}

/** Pixel rectangle in ORIGINAL (natural) image coordinates, x1<=x2, y1<=y2. */
export interface BoxXYXY {
  x1: number
  y1: number
  x2: number
  y2: number
}

export interface MatteMetadata {
  operation: string
  image_size: [number, number]
  crop_box_xyxy_px: [number, number, number, number]
  files: Record<string, string>
  warnings: string[]
  elapsed_ms: number
  model_id: string
  dtype: string
  device: string
  trimap_params: Record<string, unknown>
  crop_padding_px: number
}

export interface AutoDetection {
  method: 'approx_poly' | 'min_area_rect'
  rectangularity: number
  warnings: string[]
  source_points: [number, number][]
}

export interface DewarpMetadata {
  operation: string
  mode: string
  image_size: [number, number]
  crop_box_xyxy_px?: [number, number, number, number] | null
  output_size: [number, number]
  files: Record<string, string>
  warnings: string[]
  elapsed_ms: number
  interpolation: string
  geometry: Record<string, unknown>
  auto_detection?: AutoDetection
}

export interface MatteRequest {
  image: Blob
  filename?: string
  mask: Blob
  maskFilename?: string
  erodeKernelPx?: number
  dilateKernelPx?: number
  erodeIterations?: number
  dilateIterations?: number
  cropPaddingPx?: number
  returnDebug?: boolean
}

export interface DewarpRequest {
  image: Blob
  filename?: string
  alpha: Blob
  alphaFilename?: string
  mode: 'perspective' | 'tps' | 'auto_perspective'
  sourcePoints?: [number, number][]
  targetPoints?: [number, number][]
  outputSize?: [number, number]
  interpolation?: 'linear' | 'cubic'
}

export type MatteFileKey = 'original_mask' | 'refined_alpha' | 'refined_cutout' | 'trimap'

export interface MatteResult {
  metadata: MatteMetadata
  urls: {
    original_mask: string
    refined_alpha: string
    refined_cutout: string
    trimap?: string
  }
  blobs: {
    original_mask: Blob
    refined_alpha: Blob
    refined_cutout: Blob
    trimap?: Blob
  }
  zipBlob: Blob
  dispose: () => void
}

export type DewarpFileKey = 'warped_rgb' | 'warped_alpha' | 'warped_cutout'

export interface DewarpResult {
  metadata: DewarpMetadata
  geometry: Record<string, unknown>
  auto_detection?: AutoDetection
  autoDetection?: AutoDetection
  urls: {
    warped_rgb: string
    warped_alpha: string
    warped_cutout: string
  }
  blobs: {
    warped_rgb: Blob
    warped_alpha: Blob
    warped_cutout: Blob
  }
  zipBlob: Blob
  dispose: () => void
}

export type ExportVersion = 'original' | 'refined' | 'flattened'
export type FlattenMode = 'auto' | 'perspective' | 'tps'

export interface RefineParams {
  erodeKernelPx: number
  dilateKernelPx: number
  erodeIterations: number
  dilateIterations: number
  cropPaddingPx: number
}

