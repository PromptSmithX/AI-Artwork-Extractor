/**
 * HTTP client for the Colab API (implements ApiClient with fetch).
 */
import { parseSegmentZip } from '../zip/parseResult'
import { parseDewarpZip, parseMatteZip } from '../zip/parsePostprocess'
import { ApiError } from './errors'
import type {
  ConnectionConfig,
  DewarpRequest,
  DewarpResult,
  HealthResponse,
  MatteRequest,
  MatteResult,
  PromptSuggestion,
  SegmentAutoRequest,
  SegmentRequest,
  SegmentResult,
  SuggestRequest,
} from '../types'

export interface ApiClient {
  health(signal?: AbortSignal): Promise<HealthResponse>
  suggestPrompt(req: SuggestRequest, signal?: AbortSignal): Promise<PromptSuggestion>
  segment(req: SegmentRequest, signal?: AbortSignal): Promise<SegmentResult>
  segmentAuto(req: SegmentAutoRequest, signal?: AbortSignal): Promise<SegmentResult>
  postprocessMatte(req: MatteRequest, signal?: AbortSignal): Promise<MatteResult>
  postprocessDewarp(req: DewarpRequest, signal?: AbortSignal): Promise<DewarpResult>
}

type EndpointKind = 'health' | 'assistant' | 'segment' | 'matte' | 'dewarp'

function isCloudflareHtml(status: number, contentType: string, bodyText: string): boolean {
  if (status !== 502 && status !== 530 && status !== 524) {
    return false
  }
  const ct = contentType.toLowerCase()
  if (ct.includes('text/html')) {
    return true
  }
  const prefix = bodyText.slice(0, 500).toLowerCase()
  return (
    prefix.includes('<!doctype html') ||
    prefix.includes('<html') ||
    prefix.includes('cloudflare')
  )
}

function extractDetail(bodyText: string): string {
  try {
    const data = JSON.parse(bodyText)
    if (data && typeof data === 'object' && 'detail' in data) {
      return typeof data.detail === 'string' ? data.detail : JSON.stringify(data.detail)
    }
  } catch {
    // Not JSON, return raw text
  }
  return bodyText
}

function handleStatusError(
  status: number,
  bodyText: string,
  contentType: string,
  endpoint: EndpointKind,
): never {
  if (isCloudflareHtml(status, contentType, bodyText)) {
    throw new ApiError(
      'disconnected',
      status,
      `Cloudflare tunnel error (${status}): Colab tunnel may be down or expired.`,
    )
  }

  const detail = extractDetail(bodyText)

  if (status === 401) {
    throw new ApiError('auth', 401, detail || 'Unauthorized: invalid or missing API token.')
  }
  if (status === 409) {
    throw new ApiError('busy', 409, detail || 'Server is busy with another inference.')
  }
  if (status === 413) {
    throw new ApiError('too_large', 413, detail || 'Payload too large (exceeds max upload limit).')
  }
  if (status === 415) {
    throw new ApiError('unsupported_media', 415, detail || 'Unsupported media type.')
  }
  if (status === 422) {
    throw new ApiError('validation', 422, detail || 'Validation error.')
  }
  if (status === 424) {
    if (endpoint === 'assistant') {
      throw new ApiError(
        'assistant_bad_output',
        424,
        detail || 'Assistant returned unparseable output.',
      )
    }
  }
  if (status === 502) {
    if (endpoint === 'assistant') {
      throw new ApiError(
        'assistant_bad_output',
        502,
        detail || 'Assistant returned unparseable output after retry.',
      )
    }
    throw new ApiError('server', 502, detail || 'Bad Gateway.')
  }
  if (status === 503) {
    if (endpoint === 'assistant') {
      throw new ApiError(
        'assistant_unavailable',
        503,
        detail || 'Prompt assistant or model is currently unavailable.',
      )
    }
    if (endpoint === 'segment') {
      throw new ApiError(
        'sam_unavailable',
        503,
        detail || 'SAM 3 model is not loaded or unavailable on Colab server.',
      )
    }
    if (endpoint === 'matte' || endpoint === 'dewarp') {
      throw new ApiError(
        'feature_unavailable',
        503,
        detail || 'Feature disabled or unavailable on Colab server.',
      )
    }
    throw new ApiError('server', 503, detail || 'Service Unavailable.')
  }
  if (status === 507) {
    throw new ApiError('out_of_memory', 507, detail || 'Out of memory during post-processing.')
  }

  throw new ApiError('server', status, detail || `Server error (${status}).`)
}

export function createApiClient(config: ConnectionConfig): ApiClient {
  const baseUrl = (config.baseUrl || '').trim().replace(/\/+$/, '')
  const token = (config.token || '').trim()
  const timeoutMs = config.timeoutMs

  async function executeFetch<T>(
    endpoint: EndpointKind,
    url: string,
    options: RequestInit,
    callerSignal?: AbortSignal,
    parseResponse?: (res: Response) => Promise<T>,
  ): Promise<T> {
    const controller = new AbortController()
    let timer: ReturnType<typeof setTimeout> | undefined
    let didTimeout = false

    if (timeoutMs > 0 && Number.isFinite(timeoutMs)) {
      timer = setTimeout(() => {
        didTimeout = true
        controller.abort(new DOMException(`Request timed out after ${timeoutMs}ms`, 'TimeoutError'))
      }, timeoutMs)
    }

    const onCallerAbort = () => {
      controller.abort(callerSignal?.reason ?? new DOMException('The operation was aborted', 'AbortError'))
    }

    if (callerSignal) {
      if (callerSignal.aborted) {
        if (timer !== undefined) clearTimeout(timer)
        throw callerSignal.reason ?? new DOMException('The operation was aborted', 'AbortError')
      }
      callerSignal.addEventListener('abort', onCallerAbort, { once: true })
    }

    try {
      const res = await fetch(url, {
        ...options,
        signal: controller.signal,
      })

      if (!res.ok) {
        const bodyText = await res.text()
        const contentType = res.headers.get('content-type') || ''
        handleStatusError(res.status, bodyText, contentType, endpoint)
      }

      if (parseResponse) {
        return await parseResponse(res)
      }
      return (await res.json()) as T
    } catch (err: unknown) {
      if (callerSignal?.aborted) {
        // User cancel -> rethrow AbortError so UI can ignore it
        if (callerSignal.reason) {
          throw callerSignal.reason
        }
        if (err instanceof DOMException && err.name === 'AbortError') {
          throw err
        }
        throw new DOMException('The operation was aborted', 'AbortError')
      }

      if (didTimeout) {
        throw new ApiError('disconnected', null, `Request timed out after ${timeoutMs}ms`)
      }

      if (err instanceof ApiError) {
        throw err
      }

      // Network error or fetch TypeError
      const msg = err instanceof Error ? err.message : String(err)
      throw new ApiError('disconnected', null, `Failed to connect to ${url}: ${msg}`)
    } finally {
      if (timer !== undefined) {
        clearTimeout(timer)
      }
      if (callerSignal) {
        callerSignal.removeEventListener('abort', onCallerAbort)
      }
    }
  }

  return {
    async health(signal?: AbortSignal): Promise<HealthResponse> {
      const url = `${baseUrl}/health`
      return executeFetch<HealthResponse>('health', url, { method: 'GET' }, signal)
    },

    async suggestPrompt(req: SuggestRequest, signal?: AbortSignal): Promise<PromptSuggestion> {
      const url = `${baseUrl}/api/v1/assistant/prompt`
      const formData = new FormData()
      formData.append('image', req.image, req.filename)
      formData.append('user_request', req.userRequest ?? '')
      formData.append('scope_preference', req.scopePreference || 'auto')

      const headers: Record<string, string> = {}
      if (token) {
        headers['Authorization'] = `Bearer ${token}`
      }

      return executeFetch<PromptSuggestion>(
        'assistant',
        url,
        {
          method: 'POST',
          headers,
          body: formData,
        },
        signal,
      )
    },

    async segment(req: SegmentRequest, signal?: AbortSignal): Promise<SegmentResult> {
      const url = `${baseUrl}/api/v1/segment`
      const formData = new FormData()
      formData.append('image', req.image, req.filename)
      formData.append('mode', req.mode)

      if (req.prompt !== undefined && req.prompt !== null && req.prompt !== '') {
        formData.append('prompt', req.prompt)
      }
      if (req.bbox !== undefined && req.bbox !== null) {
        formData.append('bbox', JSON.stringify(req.bbox))
      }
      if (req.confidenceThreshold !== undefined && req.confidenceThreshold !== null) {
        formData.append('confidence_threshold', String(req.confidenceThreshold))
      }
      if (req.exportProfile !== undefined && req.exportProfile !== null) {
        formData.append('export_profile', req.exportProfile)
      }

      const headers: Record<string, string> = {}
      if (token) {
        headers['Authorization'] = `Bearer ${token}`
      }

      return executeFetch<SegmentResult>(
        'segment',
        url,
        {
          method: 'POST',
          headers,
          body: formData,
        },
        signal,
        async (res: Response) => {
          const blob = await res.blob()
          return parseSegmentZip(blob)
        },
      )
    },

    async segmentAuto(req: SegmentAutoRequest, signal?: AbortSignal): Promise<SegmentResult> {
      const url = `${baseUrl}/api/v1/segment/auto`
      const formData = new FormData()
      formData.append('image', req.image, req.filename)
      formData.append('prompts', JSON.stringify(req.prompts))

      if (req.artworkBox !== undefined && req.artworkBox !== null) {
        formData.append('artwork_box', JSON.stringify(req.artworkBox))
      }
      if (req.confidenceThreshold !== undefined && req.confidenceThreshold !== null) {
        formData.append('confidence_threshold', String(req.confidenceThreshold))
      }
      if (req.exportProfile !== undefined && req.exportProfile !== null) {
        formData.append('export_profile', req.exportProfile)
      }
      if (req.scope !== undefined && req.scope !== null && req.scope !== '') {
        formData.append('scope', req.scope)
      }

      const headers: Record<string, string> = {}
      if (token) {
        headers['Authorization'] = `Bearer ${token}`
      }

      return executeFetch<SegmentResult>(
        'segment',
        url,
        {
          method: 'POST',
          headers,
          body: formData,
        },
        signal,
        async (res: Response) => {
          const blob = await res.blob()
          return parseSegmentZip(blob)
        },
      )
    },

    async postprocessMatte(req: MatteRequest, signal?: AbortSignal): Promise<MatteResult> {
      const url = `${baseUrl}/api/v1/postprocess/matte`
      const formData = new FormData()
      formData.append('image', req.image, req.filename || 'image.png')
      formData.append('mask', req.mask, req.maskFilename || 'mask.png')

      if (req.erodeKernelPx !== undefined && req.erodeKernelPx !== null) {
        formData.append('erode_kernel_px', String(req.erodeKernelPx))
      }
      if (req.dilateKernelPx !== undefined && req.dilateKernelPx !== null) {
        formData.append('dilate_kernel_px', String(req.dilateKernelPx))
      }
      if (req.erodeIterations !== undefined && req.erodeIterations !== null) {
        formData.append('erode_iterations', String(req.erodeIterations))
      }
      if (req.dilateIterations !== undefined && req.dilateIterations !== null) {
        formData.append('dilate_iterations', String(req.dilateIterations))
      }
      if (req.cropPaddingPx !== undefined && req.cropPaddingPx !== null) {
        formData.append('crop_padding_px', String(req.cropPaddingPx))
      }
      if (req.returnDebug !== undefined && req.returnDebug !== null) {
        formData.append('return_debug', String(req.returnDebug))
      }

      const headers: Record<string, string> = {}
      if (token) {
        headers['Authorization'] = `Bearer ${token}`
      }

      return executeFetch<MatteResult>(
        'matte',
        url,
        {
          method: 'POST',
          headers,
          body: formData,
        },
        signal,
        async (res: Response) => {
          const blob = await res.blob()
          return parseMatteZip(blob)
        },
      )
    },

    async postprocessDewarp(req: DewarpRequest, signal?: AbortSignal): Promise<DewarpResult> {
      const url = `${baseUrl}/api/v1/postprocess/dewarp`
      const formData = new FormData()
      formData.append('image', req.image, req.filename || 'image.png')
      formData.append('alpha', req.alpha, req.alphaFilename || 'alpha.png')
      formData.append('mode', req.mode)

      if (req.mode !== 'auto_perspective') {
        if (req.sourcePoints !== undefined && req.sourcePoints !== null) {
          formData.append('source_points', JSON.stringify(req.sourcePoints))
        }
        if (req.targetPoints !== undefined && req.targetPoints !== null) {
          formData.append('target_points', JSON.stringify(req.targetPoints))
        }
      }
      if (req.outputSize !== undefined && req.outputSize !== null) {
        formData.append('output_size', JSON.stringify(req.outputSize))
      }
      if (req.interpolation !== undefined && req.interpolation !== null) {
        formData.append('interpolation', req.interpolation)
      }

      const headers: Record<string, string> = {}
      if (token) {
        headers['Authorization'] = `Bearer ${token}`
      }

      return executeFetch<DewarpResult>(
        'dewarp',
        url,
        {
          method: 'POST',
          headers,
          body: formData,
        },
        signal,
        async (res: Response) => {
          const blob = await res.blob()
          return parseDewarpZip(blob)
        },
      )
    },
  }
}
