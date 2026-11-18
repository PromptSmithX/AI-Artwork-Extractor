/**
 * App state (zustand). Shape fixed by the coordinator; actions implemented by W7.
 * UI (W8) reads state via useAppStore(selector) and calls actions only — no fetch in components.
 */
import { create } from 'zustand'
import { createApiClient, type ApiClient } from '../core/api/client'
import { ApiError } from '../core/api/errors'
import { loadConnectionConfig, saveConnectionConfig } from '../core/config/storage'
import {
  composeFullAlphaMask,
  composeFullCutout,
} from '../core/export/fullCutout'
import { boxToNormCxCyWh, isUsableBox } from '../core/geometry/box'
import type {
  AutoDetection,
  BoxXYXY,
  ConnectionConfig,
  DewarpResult,
  ExportVersion,
  FlattenMode,
  HealthResponse,
  MatteResult,
  Mode,
  PromptSuggestion,
  RefineParams,
  ScopePreference,
  SegmentAutoRequest,
  SegmentResult,
} from '../core/types'
import { isConvexQuad, orderQuadClockwise, rotateQuadStart } from '../features/postprocess/quadOrder'

export type RequestStatus = 'idle' | 'loading' | 'success' | 'error'

export interface PostprocessState {
  candidateId: number | null
  refineEnabled: boolean
  flattenEnabled: boolean
  refineParams: RefineParams
  refinePreview: MatteResult | null
  refined: MatteResult | null
  refineStatus: RequestStatus
  refineError: ApiError | null
  refineStartedAt: number | null

  flattenMode: FlattenMode
  points: {
    source: [number, number][]
    target: [number, number][]
  }
  pointsEdited?: boolean
  autoDetection?: AutoDetection | null
  outputSize: [number, number] | null
  flattenPreview: DewarpResult | null
  flattened: DewarpResult | null
  flattenStatus: RequestStatus
  flattenError: ApiError | null
  flattenStartedAt: number | null

  exportVersion: ExportVersion
}

export const defaultRefineParams: RefineParams = {
  erodeKernelPx: 3,
  dilateKernelPx: 5,
  erodeIterations: 1,
  dilateIterations: 1,
  cropPaddingPx: 32,
}

export function createDefaultPostprocess(
  candidateId: number | null = null,
  preserved?: {
    refineEnabled?: boolean
    flattenEnabled?: boolean
    flattenMode?: FlattenMode
    refineParams?: RefineParams
  },
): PostprocessState {
  return {
    candidateId,
    refineEnabled: preserved?.refineEnabled ?? false,
    flattenEnabled: preserved?.flattenEnabled ?? false,
    refineParams: preserved?.refineParams ? { ...preserved.refineParams } : { ...defaultRefineParams },
    refinePreview: null,
    refined: null,
    refineStatus: 'idle',
    refineError: null,
    refineStartedAt: null,

    flattenMode: preserved?.flattenMode ?? 'auto',
    points: {
      source: [],
      target: [],
    },
    pointsEdited: false,
    autoDetection: null,
    outputSize: null,
    flattenPreview: null,
    flattened: null,
    flattenStatus: 'idle',
    flattenError: null,
    flattenStartedAt: null,

    exportVersion: 'original',
  }
}

export interface LoadedImage {
  file: File
  /** Object URL for <img src>. */
  url: string
  naturalWidth: number
  naturalHeight: number
}

export interface AppState {
  // connection
  connection: ConnectionConfig
  health: HealthResponse | null
  healthStatus: RequestStatus
  healthError: ApiError | null

  // input
  image: LoadedImage | null
  imageStatus?: RequestStatus
  imageError?: string | null
  mode: Mode
  box: BoxXYXY | null
  prompt: string
  userRequest: string
  scopePreference: ScopePreference
  confidenceThreshold: number

  // assistant
  suggestion: PromptSuggestion | null
  assistantBox: [number, number, number, number] | number[] | null
  suggestStatus: RequestStatus
  suggestError: ApiError | null

  // segmentation
  result: SegmentResult | null
  segmentStatus: RequestStatus
  segmentError: ApiError | null
  /** Request start time (ms epoch) to show elapsed time while loading. */
  segmentStartedAt: number | null
  selectedCandidateId: number | null

  // postprocess
  postprocess: PostprocessState

  // actions
  setConnection: (patch: Partial<ConnectionConfig>) => void
  checkHealth: () => Promise<void>
  loadImage: (file: File) => Promise<void>
  clearImage: () => void
  setMode: (mode: Mode) => void
  setBox: (box: BoxXYXY | null) => void
  setPrompt: (prompt: string) => void
  setUserRequest: (text: string) => void
  setScopePreference: (scope: ScopePreference) => void
  setConfidenceThreshold: (value: number) => void
  askAssistant: () => Promise<void>
  autoExtract: () => Promise<void>
  /** Puts an alternative/suggested prompt into the prompt field. Never runs SAM. */
  usePrompt: (prompt: string) => void
  runSegmentation: () => Promise<void>
  cancelSegmentation: () => void
  selectCandidate: (id: number | null) => void
  getFullCutoutBlob: (candidateId: number) => Promise<Blob | null>

  // postprocess actions
  setRefineEnabled: (enabled: boolean) => void
  setFlattenEnabled: (enabled: boolean) => void
  setRefineParams: (params: Partial<RefineParams>) => void
  resetRefineParams: () => void
  previewRefine: () => Promise<void>
  applyRefine: () => Promise<void>
  discardRefine: () => void

  setFlattenMode: (mode: FlattenMode) => void
  setFlattenPoints: (
    points: { source?: [number, number][]; target?: [number, number][] },
    options?: { orderClockwise?: boolean },
  ) => void
  addFlattenPoint: (point: [number, number], targetPoint?: [number, number]) => void
  undoFlattenPoint: () => void
  resetFlattenPoints: () => void
  seedTpsGrid: (rows?: number, cols?: number) => void
  setFlattenOutputSize: (size: [number, number] | null) => void
  previewFlatten: () => Promise<void>
  applyFlatten: () => void
  discardFlatten: () => void
  rotateFlattenPoints: () => Promise<void>
  redetectAutoQuad: () => Promise<void>

  setExportVersion: (version: ExportVersion) => void
  resetPostprocess: () => void
}

type ApiClientFactory = (config: ConnectionConfig) => ApiClient

let apiClientFactory: ApiClientFactory = createApiClient

/**
 * Dependency injection hook for tests to mock ApiClient.
 */
export function setApiClientFactory(factory: ApiClientFactory | null): void {
  apiClientFactory = factory ?? createApiClient
}

function getApiClient(config: ConnectionConfig): ApiClient {
  return apiClientFactory(config)
}

export type ImageDimensionReader = (
  file: File,
  objectUrl: string,
) => Promise<{ naturalWidth: number; naturalHeight: number }>

async function defaultImageDimensionReader(
  file: File,
  objectUrl: string,
): Promise<{ naturalWidth: number; naturalHeight: number }> {
  if (typeof createImageBitmap === 'function') {
    try {
      const bmp = await createImageBitmap(file, { imageOrientation: 'from-image' })
      const dims = { naturalWidth: bmp.width, naturalHeight: bmp.height }
      bmp.close?.()
      if (dims.naturalWidth > 0 && dims.naturalHeight > 0) {
        return dims
      }
    } catch {
      // Fallback to Image element
    }
  }

  if (typeof Image !== 'undefined') {
    return new Promise((resolve, reject) => {
      const img = new Image()
      img.onload = () => {
        resolve({
          naturalWidth: img.naturalWidth || img.width,
          naturalHeight: img.naturalHeight || img.height,
        })
      }
      img.onerror = (e) => {
        reject(new Error(`Failed to decode image: ${e}`))
      }
      img.src = objectUrl
    })
  }

  throw new Error('No image decoding facility available in environment')
}

let imageDimensionReader: ImageDimensionReader = defaultImageDimensionReader

/**
 * Dependency injection hook for tests to mock image dimension reading.
 */
export function setImageDimensionReader(reader: ImageDimensionReader | null): void {
  imageDimensionReader = reader ?? defaultImageDimensionReader
}

let activeAbortController: AbortController | null = null
let flattenAbortController: AbortController | null = null
let flattenRequestId = 0

async function executeSegmentation(
  set: (partial: Partial<AppState> | ((state: AppState) => Partial<AppState>)) => void,
  get: () => AppState,
  runFn: (signal: AbortSignal) => Promise<SegmentResult>,
): Promise<SegmentResult | null> {
  const prevResult = get().result
  if (prevResult) {
    prevResult.dispose()
  }
  const prevPostprocess = get().postprocess
  prevPostprocess?.refinePreview?.dispose()
  prevPostprocess?.refined?.dispose()
  prevPostprocess?.flattenPreview?.dispose()
  prevPostprocess?.flattened?.dispose()

  if (flattenAbortController) {
    flattenAbortController.abort()
    flattenAbortController = null
  }

  const preserved = {
    refineEnabled: prevPostprocess.refineEnabled,
    flattenEnabled: prevPostprocess.flattenEnabled,
    flattenMode: prevPostprocess.flattenMode,
    refineParams: { ...prevPostprocess.refineParams },
  }

  if (activeAbortController) {
    activeAbortController.abort()
  }
  const controller = new AbortController()
  activeAbortController = controller

  set({
    result: null,
    segmentStatus: 'loading',
    segmentError: null,
    segmentStartedAt: Date.now(),
    selectedCandidateId: null,
    postprocess: createDefaultPostprocess(null, preserved),
  })

  try {
    const res = await runFn(controller.signal)

    if (activeAbortController === controller) {
      activeAbortController = null
      set({
        result: res,
        segmentStatus: 'success',
        segmentError: null,
        segmentStartedAt: null,
        selectedCandidateId: null,
      })
      return res
    } else {
      res.dispose()
      return null
    }
  } catch (err: unknown) {
    const wasAborted =
      controller.signal.aborted || (err as Error)?.name === 'AbortError'

    if (activeAbortController === controller) {
      activeAbortController = null
    }

    if (wasAborted) {
      // User cancel: return to idle without error
      set({
        segmentStatus: 'idle',
        segmentError: null,
        segmentStartedAt: null,
      })
      return null
    }

    set({
      segmentStatus: 'error',
      segmentError: err instanceof ApiError ? err : new ApiError('server', null, String(err)),
      segmentStartedAt: null,
    })
    return null
  }
}

export const useAppStore = create<AppState>()((set, get) => ({
  connection: loadConnectionConfig(),
  health: null,
  healthStatus: 'idle',
  healthError: null,

  image: null,
  imageStatus: 'idle',
  imageError: null,
  mode: 'text',
  box: null,
  prompt: '',
  userRequest: '',
  scopePreference: 'auto',
  confidenceThreshold: 0.35,

  suggestion: null,
  assistantBox: null,
  suggestStatus: 'idle',
  suggestError: null,

  result: null,
  segmentStatus: 'idle',
  segmentError: null,
  segmentStartedAt: null,
  selectedCandidateId: null,

  postprocess: createDefaultPostprocess(null),

  setConnection: (patch: Partial<ConnectionConfig>) => {
    set((state) => {
      const newConfig = { ...state.connection, ...patch }
      saveConnectionConfig(newConfig)
      return { connection: newConfig }
    })
  },

  checkHealth: async () => {
    set({ healthStatus: 'loading', healthError: null })
    try {
      const client = getApiClient(get().connection)
      const res = await client.health()
      set({ health: res, healthStatus: 'success', healthError: null })
    } catch (err: unknown) {
      set({
        health: null,
        healthStatus: 'error',
        healthError: err instanceof ApiError ? err : new ApiError('server', null, String(err)),
      })
    }
  },

  loadImage: async (file: File) => {
    const allowed = ['image/jpeg', 'image/png', 'image/webp']
    if (!file.type || !allowed.includes(file.type.toLowerCase())) {
      const errorMsg = `Unsupported image type "${file.type}". Allowed types: JPEG, PNG, WebP.`
      set({ imageStatus: 'error', imageError: errorMsg })
      return
    }

    const MAX_SIZE = 20 * 1024 * 1024
    if (file.size > MAX_SIZE) {
      const errorMsg = `Image size (${(file.size / (1024 * 1024)).toFixed(1)} MB) exceeds 20 MB limit.`
      set({ imageStatus: 'error', imageError: errorMsg })
      return
    }

    const prevImage = get().image
    const prevResult = get().result
    const prevPostprocess = get().postprocess

    if (flattenAbortController) {
      flattenAbortController.abort()
      flattenAbortController = null
    }

    if (prevImage?.url) {
      URL.revokeObjectURL(prevImage.url)
    }
    if (prevResult) {
      prevResult.dispose()
    }
    prevPostprocess?.refinePreview?.dispose()
    prevPostprocess?.refined?.dispose()
    prevPostprocess?.flattenPreview?.dispose()
    prevPostprocess?.flattened?.dispose()

    const url = URL.createObjectURL(file)
    let dimensions: { naturalWidth: number; naturalHeight: number }
    try {
      dimensions = await imageDimensionReader(file, url)
    } catch (err) {
      URL.revokeObjectURL(url)
      const errorMsg = err instanceof Error ? err.message : String(err)
      set({ imageStatus: 'error', imageError: errorMsg })
      return
    }

    set({
      image: {
        file,
        url,
        naturalWidth: dimensions.naturalWidth,
        naturalHeight: dimensions.naturalHeight,
      },
      imageStatus: 'success',
      imageError: null,
      box: null,
      suggestion: null,
      assistantBox: null,
      suggestStatus: 'idle',
      suggestError: null,
      result: null,
      segmentStatus: 'idle',
      segmentError: null,
      segmentStartedAt: null,
      selectedCandidateId: null,
      postprocess: createDefaultPostprocess(null),
    })
  },

  clearImage: () => {
    const prevImage = get().image
    const prevResult = get().result
    const prevPostprocess = get().postprocess

    if (flattenAbortController) {
      flattenAbortController.abort()
      flattenAbortController = null
    }

    if (prevImage?.url) {
      URL.revokeObjectURL(prevImage.url)
    }
    if (prevResult) {
      prevResult.dispose()
    }
    prevPostprocess?.refinePreview?.dispose()
    prevPostprocess?.refined?.dispose()
    prevPostprocess?.flattenPreview?.dispose()
    prevPostprocess?.flattened?.dispose()

    set({
      image: null,
      imageStatus: 'idle',
      imageError: null,
      box: null,
      suggestion: null,
      assistantBox: null,
      suggestStatus: 'idle',
      suggestError: null,
      result: null,
      segmentStatus: 'idle',
      segmentError: null,
      segmentStartedAt: null,
      selectedCandidateId: null,
      postprocess: createDefaultPostprocess(null),
    })
  },

  setMode: (mode: Mode) => {
    set({ mode })
  },

  setBox: (box: BoxXYXY | null) => {
    set({ box })
  },

  setPrompt: (prompt: string) => {
    set({ prompt })
  },

  setUserRequest: (userRequest: string) => {
    set({ userRequest })
  },

  setScopePreference: (scopePreference: ScopePreference) => {
    set({ scopePreference })
  },

  setConfidenceThreshold: (confidenceThreshold: number) => {
    set({ confidenceThreshold })
  },

  askAssistant: async () => {
    const { image, userRequest, scopePreference, connection, prompt, suggestion } = get()

    if (!image) {
      const err = new ApiError('validation', 422, 'Cannot request prompt suggestion without an image.')
      set({ suggestStatus: 'error', suggestError: err })
      return
    }

    const trimmedReq = (userRequest || '').trim()

    set({ suggestStatus: 'loading', suggestError: null })

    try {
      const client = getApiClient(connection)
      const res = await client.suggestPrompt({
        image: image.file,
        filename: image.file.name,
        userRequest: trimmedReq,
        scopePreference,
      })

      const prevSuggestedPrompt = suggestion?.sam_prompt
      const shouldUpdatePrompt = !prompt || prompt === prevSuggestedPrompt

      set({
        suggestion: res,
        assistantBox: res.artwork_box ?? null,
        suggestStatus: 'success',
        suggestError: null,
        prompt: shouldUpdatePrompt ? res.sam_prompt : prompt,
      })
    } catch (err: unknown) {
      set({
        suggestStatus: 'error',
        suggestError: err instanceof ApiError ? err : new ApiError('server', null, String(err)),
      })
    }
  },

  autoExtract: async () => {
    const { image, suggestStatus, segmentStatus } = get()

    if (suggestStatus === 'loading' || segmentStatus === 'loading') {
      return
    }

    if (!image) {
      const err = new ApiError('validation', 422, 'Cannot request prompt suggestion without an image.')
      set({ suggestStatus: 'error', suggestError: err })
      return
    }

    await get().askAssistant()

    const { suggestStatus: newStatus, suggestion, image: currentImage, connection, confidenceThreshold } = get()
    if (newStatus !== 'success' || !suggestion || !currentImage) {
      return
    }

    const trimmedSamPrompt = (suggestion.sam_prompt || '').trim()
    if (!trimmedSamPrompt || suggestion.needs_clarification) {
      return
    }

    set({ mode: 'text', prompt: suggestion.sam_prompt })

    const rawPrompts = [suggestion.sam_prompt, ...(suggestion.alternative_prompts || [])]
    const dedupedPrompts: string[] = []
    for (const p of rawPrompts) {
      const t = (p || '').trim()
      if (t && !dedupedPrompts.includes(t)) {
        dedupedPrompts.push(t)
      }
    }
    const finalPrompts = dedupedPrompts.slice(0, 4)

    const box = suggestion.artwork_box && suggestion.artwork_box.length === 4 ? suggestion.artwork_box : null

    const autoReq: SegmentAutoRequest = {
      image: currentImage.file,
      filename: currentImage.file.name,
      prompts: finalPrompts,
      confidenceThreshold,
    }
    if (box) {
      autoReq.artworkBox = box
    }
    if (suggestion.scope) {
      autoReq.scope = suggestion.scope
    }

    const res = await executeSegmentation(set, get, async (signal) => {
      const client = getApiClient(connection)
      return client.segmentAuto(autoReq, signal)
    })

    if (res && res.candidates.length > 0) {
      get().selectCandidate(res.candidates[0].meta.id)
    }
  },

  usePrompt: (prompt: string) => {
    set({ prompt })
  },

  runSegmentation: async () => {
    const { image, mode, prompt, box, confidenceThreshold, connection } = get()

    if (!image) {
      const err = new ApiError('validation', 422, 'Cannot run segmentation without an image.')
      set({ segmentStatus: 'error', segmentError: err })
      return
    }

    const trimmedPrompt = (prompt || '').trim()
    if ((mode === 'text' || mode === 'text_box') && !trimmedPrompt) {
      const err = new ApiError('validation', 422, 'Prompt is required for text and text_box mode.')
      set({ segmentStatus: 'error', segmentError: err })
      return
    }

    if ((mode === 'box' || mode === 'text_box') && !isUsableBox(box)) {
      const err = new ApiError('validation', 422, 'A usable bounding box is required for box and text_box mode.')
      set({ segmentStatus: 'error', segmentError: err })
      return
    }

    let normBbox: [number, number, number, number] | undefined
    if ((mode === 'box' || mode === 'text_box') && box) {
      try {
        normBbox = boxToNormCxCyWh(box, image.naturalWidth, image.naturalHeight)
      } catch (err) {
        const errObj = new ApiError(
          'validation',
          422,
          `Invalid bounding box: ${err instanceof Error ? err.message : String(err)}`,
        )
        set({ segmentStatus: 'error', segmentError: errObj })
        return
      }
    }

    await executeSegmentation(set, get, async (signal) => {
      const client = getApiClient(connection)
      return client.segment(
        {
          image: image.file,
          filename: image.file.name,
          mode,
          prompt: mode === 'box' ? undefined : trimmedPrompt,
          bbox: normBbox,
          confidenceThreshold,
        },
        signal,
      )
    })
  },

  cancelSegmentation: () => {
    if (activeAbortController) {
      activeAbortController.abort()
      activeAbortController = null
    }
    set({
      segmentStatus: 'idle',
      segmentStartedAt: null,
    })
  },

  selectCandidate: (id: number | null) => {
    const current = get().postprocess
    if (current.candidateId !== id) {
      if (flattenAbortController) {
        flattenAbortController.abort()
        flattenAbortController = null
      }
      current.refinePreview?.dispose()
      current.refined?.dispose()
      current.flattenPreview?.dispose()
      current.flattened?.dispose()

      const preserved = {
        refineEnabled: current.refineEnabled,
        flattenEnabled: current.flattenEnabled,
        flattenMode: current.flattenMode,
        refineParams: { ...current.refineParams },
      }

      set({
        selectedCandidateId: id,
        postprocess: createDefaultPostprocess(id, preserved),
      })

      if (id !== null && preserved.flattenEnabled && preserved.flattenMode === 'auto') {
        get().previewFlatten()
      }
    } else {
      set({ selectedCandidateId: id })
    }
  },

  setRefineEnabled: (enabled: boolean) => {
    set((s) => ({ postprocess: { ...s.postprocess, refineEnabled: enabled } }))
  },

  setFlattenEnabled: (enabled: boolean) => {
    if (!enabled && flattenAbortController) {
      flattenAbortController.abort()
      flattenAbortController = null
    }
    set((s) => ({ postprocess: { ...s.postprocess, flattenEnabled: enabled } }))
    if (enabled && get().postprocess.flattenMode === 'auto' && get().selectedCandidateId !== null) {
      get().previewFlatten()
    }
  },

  setRefineParams: (params: Partial<RefineParams>) => {
    set((s) => ({
      postprocess: {
        ...s.postprocess,
        refineParams: { ...s.postprocess.refineParams, ...params },
      },
    }))
  },

  resetRefineParams: () => {
    set((s) => ({
      postprocess: {
        ...s.postprocess,
        refineParams: { ...defaultRefineParams },
      },
    }))
  },

  previewRefine: async () => {
    const { image, result, selectedCandidateId, connection, postprocess } = get()
    if (!image) {
      const err = new ApiError('validation', 422, 'Cannot refine without an image.')
      set((s) => ({ postprocess: { ...s.postprocess, refineStatus: 'error', refineError: err } }))
      return
    }

    const candidate = result?.candidates.find((c) => c.meta.id === selectedCandidateId)
    if (!candidate) {
      const err = new ApiError('validation', 422, 'Cannot refine without a selected candidate.')
      set((s) => ({ postprocess: { ...s.postprocess, refineStatus: 'error', refineError: err } }))
      return
    }

    set((s) => ({
      postprocess: {
        ...s.postprocess,
        refineStatus: 'loading',
        refineError: null,
        refineStartedAt: Date.now(),
      },
    }))

    try {
      const client = getApiClient(connection)
      let imgBlob: Blob
      let maskBlob: Blob

      if (postprocess.flattened) {
        imgBlob = postprocess.flattened.blobs.warped_rgb
        maskBlob = postprocess.flattened.blobs.warped_alpha
      } else {
        imgBlob = image.file
        if (candidate.blobs.mask) {
          maskBlob = candidate.blobs.mask
        } else if (candidate.blobs.cutout_crop && candidate.meta.crop_box_xyxy_px && result) {
          maskBlob = await composeFullAlphaMask(
            candidate.blobs.cutout_crop,
            candidate.meta.crop_box_xyxy_px,
            result.metadata.image_size,
          )
        } else {
          throw new ApiError('validation', 422, 'Candidate mask is missing.')
        }
      }

      const res = await client.postprocessMatte({
        image: imgBlob,
        mask: maskBlob,
        erodeKernelPx: postprocess.refineParams.erodeKernelPx,
        dilateKernelPx: postprocess.refineParams.dilateKernelPx,
        erodeIterations: postprocess.refineParams.erodeIterations,
        dilateIterations: postprocess.refineParams.dilateIterations,
        cropPaddingPx: postprocess.refineParams.cropPaddingPx,
        returnDebug: true,
      })

      const prevPreview = get().postprocess.refinePreview
      if (prevPreview) {
        prevPreview.dispose()
      }

      set((s) => ({
        postprocess: {
          ...s.postprocess,
          refinePreview: res,
          refineStatus: 'success',
          refineError: null,
          refineStartedAt: null,
        },
      }))
    } catch (err: unknown) {
      set((s) => ({
        postprocess: {
          ...s.postprocess,
          refineStatus: 'error',
          refineError: err instanceof ApiError ? err : new ApiError('server', null, String(err)),
          refineStartedAt: null,
        },
      }))
    }
  },

  applyRefine: async () => {
    const { postprocess } = get()
    const preview = postprocess.refinePreview
    if (!preview) return

    try {
      if (postprocess.flattened) {
        const flattened = postprocess.flattened
        const cropBox = preview.metadata.crop_box_xyxy_px
        const outSize: [number, number] = [
          flattened.metadata.output_size[0],
          flattened.metadata.output_size[1],
        ]

        const newCutoutBlob = await composeFullCutout(
          preview.blobs.refined_cutout,
          cropBox,
          outSize,
        )
        const newAlphaBlob = await composeFullAlphaMask(
          preview.blobs.refined_alpha,
          cropBox,
          outSize,
        )

        const newCutoutUrl = URL.createObjectURL(newCutoutBlob)
        const newAlphaUrl = URL.createObjectURL(newAlphaBlob)
        const oldDispose = flattened.dispose

        const newFlattened: DewarpResult = {
          ...flattened,
          blobs: {
            ...flattened.blobs,
            warped_cutout: newCutoutBlob,
            warped_alpha: newAlphaBlob,
          },
          urls: {
            ...flattened.urls,
            warped_cutout: newCutoutUrl,
            warped_alpha: newAlphaUrl,
          },
          dispose: () => {
            URL.revokeObjectURL(newCutoutUrl)
            URL.revokeObjectURL(newAlphaUrl)
            oldDispose()
          },
        }

        preview.dispose()

        set((s) => ({
          postprocess: {
            ...s.postprocess,
            flattened: newFlattened,
            refinePreview: null,
            refineStatus: 'idle',
            refineError: null,
            exportVersion: 'flattened',
          },
        }))
      } else {
        const prevRefined = postprocess.refined
        if (prevRefined) {
          prevRefined.dispose()
        }

        set((s) => ({
          postprocess: {
            ...s.postprocess,
            refined: preview,
            refinePreview: null,
            refineStatus: 'idle',
            refineError: null,
            exportVersion: 'refined',
          },
        }))
      }
    } catch (err: unknown) {
      set((s) => ({
        postprocess: {
          ...s.postprocess,
          refineStatus: 'error',
          refineError: err instanceof ApiError ? err : new ApiError('server', null, String(err)),
        },
      }))
    }
  },

  discardRefine: () => {
    const preview = get().postprocess.refinePreview
    if (preview) {
      preview.dispose()
    }
    set((s) => {
      let exportVer = s.postprocess.exportVersion
      if (exportVer === 'refined' && !s.postprocess.refined) {
        exportVer = 'original'
      }
      return {
        postprocess: {
          ...s.postprocess,
          refinePreview: null,
          refineStatus: 'idle',
          refineError: null,
          refineStartedAt: null,
          exportVersion: exportVer,
        },
      }
    })
  },

  setFlattenMode: (mode: FlattenMode) => {
    if (mode !== 'auto' && flattenAbortController) {
      flattenAbortController.abort()
      flattenAbortController = null
    }
    set((s) => ({ postprocess: { ...s.postprocess, flattenMode: mode } }))
    if (mode === 'auto' && get().postprocess.flattenEnabled && get().selectedCandidateId !== null) {
      get().previewFlatten()
    }
  },

  setFlattenPoints: (
    points: { source?: [number, number][]; target?: [number, number][] },
    options?: { orderClockwise?: boolean },
  ) => {
    set((s) => {
      let newSource = points.source ?? s.postprocess.points.source
      if (
        options?.orderClockwise &&
        newSource.length === 4 &&
        (s.postprocess.flattenMode === 'perspective' || s.postprocess.flattenMode === 'auto')
      ) {
        try {
          newSource = orderQuadClockwise(newSource)
        } catch {
          // ignore
        }
      }
      const isAuto = s.postprocess.flattenMode === 'auto'
      const isEditingSource = points.source !== undefined
      return {
        postprocess: {
          ...s.postprocess,
          points: {
            source: newSource,
            target: points.target ?? s.postprocess.points.target,
          },
          pointsEdited: isAuto && isEditingSource ? true : s.postprocess.pointsEdited,
        },
      }
    })
  },

  addFlattenPoint: (point: [number, number], targetPoint?: [number, number]) => {
    set((s) => {
      const mode = s.postprocess.flattenMode
      if (mode === 'perspective' || mode === 'auto') {
        if (s.postprocess.points.source.length >= 4) {
          return s
        }
        let nextSource = [...s.postprocess.points.source, point]
        if (nextSource.length === 4) {
          try {
            nextSource = orderQuadClockwise(nextSource)
          } catch {
            // ignore
          }
        }
        return {
          postprocess: {
            ...s.postprocess,
            points: {
              ...s.postprocess.points,
              source: nextSource,
            },
            pointsEdited: mode === 'auto' ? true : s.postprocess.pointsEdited,
          },
        }
      } else {
        const dst = targetPoint ?? point
        return {
          postprocess: {
            ...s.postprocess,
            points: {
              source: [...s.postprocess.points.source, point],
              target: [...s.postprocess.points.target, dst],
            },
          },
        }
      }
    })
  },

  undoFlattenPoint: () => {
    set((s) => ({
      postprocess: {
        ...s.postprocess,
        points: {
          source: s.postprocess.points.source.slice(0, -1),
          target: s.postprocess.points.target.slice(0, -1),
        },
      },
    }))
  },

  resetFlattenPoints: () => {
    set((s) => ({
      postprocess: {
        ...s.postprocess,
        points: {
          source: [],
          target: [],
        },
      },
    }))
  },

  seedTpsGrid: (rows = 3, cols = 3) => {
    const { result, selectedCandidateId } = get()
    const candidate = result?.candidates.find((c) => c.meta.id === selectedCandidateId)
    if (!candidate) return

    const [x1, y1, x2, y2] = candidate.meta.bbox_xyxy_px
    const w = Math.max(1, x2 - x1)
    const h = Math.max(1, y2 - y1)

    const pts: [number, number][] = []
    for (let r = 0; r < rows; r++) {
      const y = Math.round(y1 + (r / (rows - 1)) * h)
      for (let c = 0; c < cols; c++) {
        const x = Math.round(x1 + (c / (cols - 1)) * w)
        pts.push([x, y])
      }
    }

    set((s) => ({
      postprocess: {
        ...s.postprocess,
        points: {
          source: [...pts],
          target: [...pts],
        },
        outputSize: [Math.round(w), Math.round(h)],
      },
    }))
  },

  setFlattenOutputSize: (size: [number, number] | null) => {
    set((s) => ({ postprocess: { ...s.postprocess, outputSize: size } }))
  },

  previewFlatten: async () => {
    if (flattenAbortController) {
      flattenAbortController.abort()
      flattenAbortController = null
    }
    flattenRequestId++
    const currentRequestId = flattenRequestId

    const { image, result, selectedCandidateId, connection, postprocess } = get()
    if (!image) {
      const err = new ApiError('validation', 422, 'Cannot flatten without an image.')
      set((s) => ({ postprocess: { ...s.postprocess, flattenStatus: 'error', flattenError: err } }))
      return
    }

    const candidate = result?.candidates.find((c) => c.meta.id === selectedCandidateId)
    if (!candidate) {
      const err = new ApiError('validation', 422, 'Cannot flatten without a selected candidate.')
      set((s) => ({ postprocess: { ...s.postprocess, flattenStatus: 'error', flattenError: err } }))
      return
    }

    let apiMode: 'perspective' | 'tps' | 'auto_perspective'
    if (postprocess.flattenMode === 'auto') {
      apiMode = postprocess.pointsEdited ? 'perspective' : 'auto_perspective'
    } else if (postprocess.flattenMode === 'perspective') {
      apiMode = 'perspective'
    } else {
      apiMode = 'tps'
    }

    if (apiMode === 'perspective') {
      if (postprocess.points.source.length !== 4) {
        const err = new ApiError('validation', 422, 'Perspective mode requires exactly 4 corner points (TL, TR, BR, BL).')
        set((s) => ({ postprocess: { ...s.postprocess, flattenStatus: 'error', flattenError: err } }))
        return
      }
      for (const [x, y] of postprocess.points.source) {
        if (x < 0 || x > image.naturalWidth || y < 0 || y > image.naturalHeight) {
          const err = new ApiError('validation', 422, 'Source points must be inside image bounds.')
          set((s) => ({ postprocess: { ...s.postprocess, flattenStatus: 'error', flattenError: err } }))
          return
        }
      }
      if (!isConvexQuad(postprocess.points.source)) {
        const err = new ApiError('validation', 422, '4 góc tạo thành hình lõm/suy biến — hãy kéo lại góc.')
        set((s) => ({ postprocess: { ...s.postprocess, flattenStatus: 'error', flattenError: err } }))
        return
      }
    } else if (apiMode === 'tps') {
      if (postprocess.points.source.length < 4) {
        const err = new ApiError('validation', 422, 'TPS mode requires at least 4 control points.')
        set((s) => ({ postprocess: { ...s.postprocess, flattenStatus: 'error', flattenError: err } }))
        return
      }
      if (postprocess.points.source.length !== postprocess.points.target.length) {
        const err = new ApiError('validation', 422, 'Source and target point counts must match in TPS mode.')
        set((s) => ({ postprocess: { ...s.postprocess, flattenStatus: 'error', flattenError: err } }))
        return
      }
      if (!postprocess.outputSize || postprocess.outputSize[0] <= 0 || postprocess.outputSize[1] <= 0) {
        const err = new ApiError('validation', 422, 'Output size [width, height] is required for TPS mode.')
        set((s) => ({ postprocess: { ...s.postprocess, flattenStatus: 'error', flattenError: err } }))
        return
      }
      for (const [x, y] of postprocess.points.source) {
        if (x < 0 || x > image.naturalWidth || y < 0 || y > image.naturalHeight) {
          const err = new ApiError('validation', 422, 'Source points must be inside image bounds.')
          set((s) => ({ postprocess: { ...s.postprocess, flattenStatus: 'error', flattenError: err } }))
          return
        }
      }
    }

    const controller = new AbortController()
    flattenAbortController = controller
    const currentCandidateId = selectedCandidateId

    set((s) => ({
      postprocess: {
        ...s.postprocess,
        flattenStatus: 'loading',
        flattenError: null,
        flattenStartedAt: Date.now(),
      },
    }))

    try {
      const client = getApiClient(connection)
      let alphaBlob: Blob

      if (postprocess.refined) {
        alphaBlob = await composeFullAlphaMask(
          postprocess.refined.blobs.refined_alpha,
          postprocess.refined.metadata.crop_box_xyxy_px,
          [image.naturalWidth, image.naturalHeight],
        )
      } else if (candidate.blobs.mask) {
        alphaBlob = candidate.blobs.mask
      } else if (candidate.blobs.cutout_crop && candidate.meta.crop_box_xyxy_px) {
        alphaBlob = await composeFullAlphaMask(
          candidate.blobs.cutout_crop,
          candidate.meta.crop_box_xyxy_px,
          [image.naturalWidth, image.naturalHeight],
        )
      } else {
        throw new ApiError('validation', 422, 'Candidate mask is missing.')
      }

      const res = await client.postprocessDewarp(
        {
          image: image.file,
          alpha: alphaBlob,
          mode: apiMode,
          sourcePoints: apiMode === 'auto_perspective' ? undefined : postprocess.points.source,
          targetPoints: apiMode === 'tps' ? postprocess.points.target : undefined,
          outputSize: postprocess.outputSize ?? undefined,
        },
        controller.signal,
      )

      const isStale =
        flattenRequestId !== currentRequestId ||
        get().selectedCandidateId !== currentCandidateId ||
        controller.signal.aborted

      if (isStale) {
        res.dispose()
        return
      }

      if (flattenAbortController === controller) {
        flattenAbortController = null
      }

      const prevPreview = get().postprocess.flattenPreview
      if (prevPreview) {
        prevPreview.dispose()
      }

      const autoDet =
        res.auto_detection ||
        (res.geometry?.auto_detection as AutoDetection) ||
        res.metadata?.auto_detection ||
        null

      set((s) => {
        let newSourcePoints = s.postprocess.points.source
        if (apiMode === 'auto_perspective' && autoDet?.source_points) {
          newSourcePoints = autoDet.source_points
        }
        return {
          postprocess: {
            ...s.postprocess,
            points: {
              ...s.postprocess.points,
              source: newSourcePoints,
            },
            pointsEdited: apiMode === 'auto_perspective' ? false : s.postprocess.pointsEdited,
            autoDetection: autoDet ?? s.postprocess.autoDetection,
            flattenPreview: res,
            flattenStatus: 'success',
            flattenError: null,
            flattenStartedAt: null,
          },
        }
      })
    } catch (err: unknown) {
      const wasAborted =
        controller.signal.aborted ||
        (err as Error)?.name === 'AbortError' ||
        (err instanceof DOMException && err.name === 'AbortError')

      if (flattenAbortController === controller) {
        flattenAbortController = null
      }

      if (wasAborted) {
        // Aborted requests must not set an error status or show a toast
        return
      }

      if (
        flattenRequestId !== currentRequestId ||
        get().selectedCandidateId !== currentCandidateId
      ) {
        return
      }

      set((s) => ({
        postprocess: {
          ...s.postprocess,
          flattenStatus: 'error',
          flattenError: err instanceof ApiError ? err : new ApiError('server', null, String(err)),
          flattenStartedAt: null,
        },
      }))
    }
  },

  applyFlatten: () => {
    const { postprocess } = get()
    const preview = postprocess.flattenPreview
    if (!preview) return

    const prevFlattened = postprocess.flattened
    if (prevFlattened) {
      prevFlattened.dispose()
    }

    set((s) => ({
      postprocess: {
        ...s.postprocess,
        flattened: preview,
        flattenPreview: null,
        exportVersion: 'flattened',
      },
    }))
  },

  discardFlatten: () => {
    const preview = get().postprocess.flattenPreview
    if (preview) {
      preview.dispose()
    }
    set((s) => {
      let exportVer = s.postprocess.exportVersion
      if (exportVer === 'flattened' && !s.postprocess.flattened) {
        exportVer = 'original'
      }
      return {
        postprocess: {
          ...s.postprocess,
          flattenPreview: null,
          flattenStatus: 'idle',
          flattenError: null,
          flattenStartedAt: null,
          exportVersion: exportVer,
        },
      }
    })
  },

  rotateFlattenPoints: async () => {
    const currentPts = get().postprocess.points.source
    if (currentPts.length !== 4) return
    const rotated = rotateQuadStart(currentPts, 1)

    set((s) => ({
      postprocess: {
        ...s.postprocess,
        points: {
          ...s.postprocess.points,
          source: rotated,
        },
        pointsEdited: s.postprocess.flattenMode === 'auto' ? true : s.postprocess.pointsEdited,
      },
    }))

    if (get().postprocess.flattenPreview) {
      await get().previewFlatten()
    }
  },

  redetectAutoQuad: async () => {
    set((s) => ({
      postprocess: {
        ...s.postprocess,
        pointsEdited: false,
      },
    }))
    await get().previewFlatten()
  },

  setExportVersion: (version: ExportVersion) => {
    const { postprocess } = get()
    if (version === 'refined' && !postprocess.refined) {
      set((s) => ({ postprocess: { ...s.postprocess, exportVersion: 'original' } }))
      return
    }
    if (version === 'flattened' && !postprocess.flattened) {
      set((s) => ({ postprocess: { ...s.postprocess, exportVersion: 'original' } }))
      return
    }
    set((s) => ({ postprocess: { ...s.postprocess, exportVersion: version } }))
  },

  resetPostprocess: () => {
    const { postprocess } = get()
    postprocess.refinePreview?.dispose()
    postprocess.refined?.dispose()
    postprocess.flattenPreview?.dispose()
    postprocess.flattened?.dispose()
    set({ postprocess: createDefaultPostprocess(get().selectedCandidateId) })
  },

  getFullCutoutBlob: async (candidateId: number): Promise<Blob | null> => {
    const result = get().result
    if (!result) return null

    const candidate = result.candidates.find((c) => c.meta.id === candidateId)
    if (!candidate) return null

    if (candidate.blobs.cutout) {
      return candidate.blobs.cutout
    }

    const cropBlob = candidate.blobs.cutout_crop
    const cropBox = candidate.meta.crop_box_xyxy_px
    const imageSize = result.metadata.image_size

    if (!cropBlob || !cropBox || !imageSize) {
      return null
    }

    try {
      const fullBlob = await composeFullCutout(cropBlob, cropBox, imageSize)
      candidate.blobs.cutout = fullBlob

      if (!candidate.urls.cutout) {
        const url = URL.createObjectURL(fullBlob)
        candidate.urls.cutout = url
        const prevDispose = result.dispose
        result.dispose = () => {
          URL.revokeObjectURL(url)
          prevDispose()
        }
      }

      return fullBlob
    } catch {
      return null
    }
  },
}))
