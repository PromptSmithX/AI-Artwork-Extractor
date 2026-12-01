import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'
import { ApiError } from '../core/api/errors'
import { setCanvasFactory, setImageBitmapLoader } from '../core/export/fullCutout'
import { createDefaultPostprocess, setApiClientFactory, setImageDimensionReader, useAppStore } from './store'
import type { ApiClient } from '../core/api/client'
import type {
  CandidateAssets,
  DewarpResult,
  HealthResponse,
  MatteResult,
  PromptSuggestion,
  SegmentResult,
} from '../core/types'

describe('useAppStore', () => {
  let mockApiClient: Partial<ApiClient>

  beforeEach(() => {
    localStorage.clear()
    setImageDimensionReader(async () => ({ naturalWidth: 800, naturalHeight: 600 }))
    useAppStore.setState({
      connection: { baseUrl: 'http://localhost:8000', token: 'test-token', timeoutMs: 10_000 },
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
    })

    mockApiClient = {
      health: vi.fn(),
      suggestPrompt: vi.fn(),
      segment: vi.fn(),
      segmentAuto: vi.fn(),
    }
    setApiClientFactory(() => mockApiClient as ApiClient)
  })

  afterEach(() => {
    setApiClientFactory(null)
    setImageDimensionReader(null)
    vi.restoreAllMocks()
  })

  describe('connection & health', () => {
    it('updates connection and persists to storage', () => {
      useAppStore.getState().setConnection({ baseUrl: 'https://new-api.com', token: 'new-tok' })
      expect(useAppStore.getState().connection.baseUrl).toBe('https://new-api.com')
      expect(useAppStore.getState().connection.token).toBe('new-tok')
      expect(localStorage.getItem('aae.baseUrl')).toBe('https://new-api.com')
      expect(localStorage.getItem('aae.token')).toBe('new-tok')
    })

    it('checkHealth sets health on success', async () => {
      const healthData: HealthResponse = {
        status: 'ok',
        gpu: 'T4',
        sam3_loaded: true,
        qwen_loaded: true,
        prompt_assistant_available: true,
        busy: false,
      }
      vi.mocked(mockApiClient.health!).mockResolvedValue(healthData)

      await useAppStore.getState().checkHealth()

      expect(useAppStore.getState().healthStatus).toBe('success')
      expect(useAppStore.getState().health).toEqual(healthData)
      expect(useAppStore.getState().healthError).toBeNull()
    })

    it('checkHealth sets healthError on failure', async () => {
      vi.mocked(mockApiClient.health!).mockRejectedValue(new ApiError('disconnected', null, 'Connection failed'))

      await useAppStore.getState().checkHealth()

      expect(useAppStore.getState().healthStatus).toBe('error')
      expect(useAppStore.getState().health).toBeNull()
      expect(useAppStore.getState().healthError?.kind).toBe('disconnected')
    })
  })

  describe('loadImage & clearImage', () => {
    it('loads image, creates URL, and resets downstream state', async () => {
      const revokeSpy = vi.spyOn(URL, 'revokeObjectURL')
      vi.spyOn(URL, 'createObjectURL').mockReturnValue('blob:mock-image')

      const dummyFile = new File(['dummy'], 'sample.png', { type: 'image/png' })

      // Pre-set some downstream fields
      useAppStore.setState({
        box: { x1: 10, y1: 10, x2: 50, y2: 50 },
        selectedCandidateId: 3,
      })

      await useAppStore.getState().loadImage(dummyFile)

      const state = useAppStore.getState()
      expect(state.image).toBeDefined()
      expect(state.image?.url).toBe('blob:mock-image')
      expect(state.image?.naturalWidth).toBe(800)
      expect(state.image?.naturalHeight).toBe(600)
      expect(state.imageStatus).toBe('success')
      expect(state.imageError).toBeNull()
      expect(state.box).toBeNull()
      expect(state.selectedCandidateId).toBeNull()

      // Loading another image revokes the previous one
      setImageDimensionReader(async () => ({ naturalWidth: 1000, naturalHeight: 500 }))
      const dummyFile2 = new File(['dummy2'], 'sample2.jpg', { type: 'image/jpeg' })

      await useAppStore.getState().loadImage(dummyFile2)
      expect(revokeSpy).toHaveBeenCalledWith('blob:mock-image')
      expect(useAppStore.getState().image?.naturalWidth).toBe(1000)
    })

    it('rejects unsupported file type without throwing', async () => {
      const badFile = new File(['text'], 'notes.txt', { type: 'text/plain' })
      await useAppStore.getState().loadImage(badFile)
      expect(useAppStore.getState().imageStatus).toBe('error')
      expect(useAppStore.getState().imageError).toContain('Unsupported image type')
      expect(useAppStore.getState().image).toBeNull()
    })

    it('rejects image over 20 MB without throwing', async () => {
      const largeFile = new File([''], 'huge.png', { type: 'image/png' })
      Object.defineProperty(largeFile, 'size', { value: 25 * 1024 * 1024 })
      await useAppStore.getState().loadImage(largeFile)
      expect(useAppStore.getState().imageStatus).toBe('error')
      expect(useAppStore.getState().imageError).toContain('exceeds 20 MB')
    })

    it('handles image decoding failure without throwing', async () => {
      setImageDimensionReader(async () => {
        throw new Error('Image decoding failed')
      })
      const dummyFile = new File(['dummy'], 'broken.png', { type: 'image/png' })
      await useAppStore.getState().loadImage(dummyFile)
      expect(useAppStore.getState().imageStatus).toBe('error')
      expect(useAppStore.getState().imageError).toContain('Image decoding failed')
    })

    it('clearImage revokes URL and resets image state', () => {
      const revokeSpy = vi.spyOn(URL, 'revokeObjectURL')
      useAppStore.setState({
        image: {
          file: new File([''], 'test.png', { type: 'image/png' }),
          url: 'blob:test-url',
          naturalWidth: 100,
          naturalHeight: 100,
        },
        box: { x1: 0, y1: 0, x2: 10, y2: 10 },
        assistantBox: [100, 200, 300, 400],
      })

      useAppStore.getState().clearImage()

      expect(revokeSpy).toHaveBeenCalledWith('blob:test-url')
      expect(useAppStore.getState().image).toBeNull()
      expect(useAppStore.getState().box).toBeNull()
      expect(useAppStore.getState().assistantBox).toBeNull()
    })
  })

  describe('askAssistant & usePrompt', () => {
    it('requires image; allows empty userRequest for auto mode', async () => {
      // No image
      await useAppStore.getState().askAssistant()
      expect(useAppStore.getState().suggestStatus).toBe('error')
      expect(useAppStore.getState().suggestError?.kind).toBe('validation')

      // Has image, empty userRequest -> succeeds in auto mode
      const suggestion: PromptSuggestion = {
        target_description: 'patch',
        scope: 'entire_patch',
        sam_prompt: 'patch',
        alternative_prompts: [],
        location_hint: '',
        needs_clarification: false,
        clarification_question: '',
        reason: 'auto',
      }
      vi.mocked(mockApiClient.suggestPrompt!).mockResolvedValue(suggestion)

      useAppStore.setState({
        image: { file: new File([''], 't.png', { type: 'image/png' }), url: 'blob:t', naturalWidth: 10, naturalHeight: 10 },
        userRequest: '   ',
        suggestStatus: 'idle',
      })
      await useAppStore.getState().askAssistant()
      expect(useAppStore.getState().suggestStatus).toBe('success')
      expect(mockApiClient.suggestPrompt).toHaveBeenCalledWith(
        expect.objectContaining({ userRequest: '' }),
      )
    })

    it('puts sam_prompt in prompt field if prompt was empty', async () => {
      const suggestion: PromptSuggestion = {
        target_description: 'dragon',
        scope: 'entire_patch',
        sam_prompt: 'golden dragon patch',
        alternative_prompts: ['dragon embroidery'],
        location_hint: 'center',
        needs_clarification: false,
        clarification_question: '',
        reason: 'ok',
      }
      vi.mocked(mockApiClient.suggestPrompt!).mockResolvedValue(suggestion)

      useAppStore.setState({
        image: { file: new File([''], 't.png', { type: 'image/png' }), url: 'blob:t', naturalWidth: 10, naturalHeight: 10 },
        userRequest: 'lấy con rồng',
        prompt: '',
      })

      await useAppStore.getState().askAssistant()

      expect(useAppStore.getState().suggestStatus).toBe('success')
      expect(useAppStore.getState().suggestion).toEqual(suggestion)
      expect(useAppStore.getState().prompt).toBe('golden dragon patch')
    })

    it('overwrites prompt if prompt was the previous suggestion, but preserves user edit', async () => {
      const prevSuggestion: PromptSuggestion = {
        target_description: 'dragon',
        scope: 'entire_patch',
        sam_prompt: 'old dragon patch',
        alternative_prompts: [],
        location_hint: '',
        needs_clarification: false,
        clarification_question: '',
        reason: 'ok',
      }
      const newSuggestion: PromptSuggestion = {
        ...prevSuggestion,
        sam_prompt: 'new dragon patch',
      }
      vi.mocked(mockApiClient.suggestPrompt!).mockResolvedValue(newSuggestion)

      // Case 1: prompt === prevSuggestion.sam_prompt -> gets updated
      useAppStore.setState({
        image: { file: new File([''], 't.png', { type: 'image/png' }), url: 'blob:t', naturalWidth: 10, naturalHeight: 10 },
        userRequest: 'lấy con rồng khác',
        suggestion: prevSuggestion,
        prompt: 'old dragon patch',
      })
      await useAppStore.getState().askAssistant()
      expect(useAppStore.getState().prompt).toBe('new dragon patch')

      // Case 2: prompt was manually edited by user -> preserved!
      useAppStore.setState({
        suggestion: prevSuggestion,
        prompt: 'my custom dragon prompt',
      })
      await useAppStore.getState().askAssistant()
      expect(useAppStore.getState().prompt).toBe('my custom dragon prompt')
    })

    it('sets assistantBox when artwork_box is present in suggestion', async () => {
      const suggestion: PromptSuggestion = {
        target_description: 'patch',
        scope: 'entire_patch',
        sam_prompt: 'patch',
        alternative_prompts: [],
        location_hint: '',
        needs_clarification: false,
        clarification_question: '',
        reason: 'test',
        artwork_box: [100, 150, 400, 450],
      }
      vi.mocked(mockApiClient.suggestPrompt!).mockResolvedValue(suggestion)
      useAppStore.setState({
        image: { file: new File([''], 't.png', { type: 'image/png' }), url: 'blob:t', naturalWidth: 10, naturalHeight: 10 },
      })
      await useAppStore.getState().askAssistant()
      expect(useAppStore.getState().assistantBox).toEqual([100, 150, 400, 450])
    })

    it('usePrompt sets prompt only and never triggers segmentation', () => {
      useAppStore.getState().usePrompt('alternative prompt')
      expect(useAppStore.getState().prompt).toBe('alternative prompt')
      expect(mockApiClient.segment).not.toHaveBeenCalled()
    })
  })

  describe('autoExtract', () => {
    const dummyImage = {
      file: new File([''], 'test.png', { type: 'image/png' }),
      url: 'blob:test',
      naturalWidth: 800,
      naturalHeight: 600,
    }

    const mockCandidate1: CandidateAssets = {
      meta: {
        id: 10,
        score: 0.95,
        bbox_xyxy_px: [100, 100, 300, 300],
        mask_area_px: 40000,
        files: {},
      },
      urls: {},
      blobs: {},
    }

    const mockCandidate2: CandidateAssets = {
      meta: {
        id: 20,
        score: 0.88,
        bbox_xyxy_px: [150, 150, 250, 250],
        mask_area_px: 20000,
        files: {},
      },
      urls: {},
      blobs: {},
    }

    const mockResult: SegmentResult = {
      metadata: {
        prompt: 'embroidered patch',
        mode: 'auto',
        bbox_input: null,
        image_size: [800, 600],
        confidence_threshold: 0.35,
        crop_padding_px: 16,
        elapsed_ms: 50,
        num_candidates: 2,
        candidates: [mockCandidate1.meta, mockCandidate2.meta],
      },
      candidates: [mockCandidate1, mockCandidate2],
      zipBlob: new Blob(['']),
      dispose: vi.fn(),
    }

    beforeEach(() => {
      useAppStore.setState({
        image: dummyImage,
        mode: 'box',
        prompt: 'old-prompt',
      })
      vi.mocked(mockApiClient.segmentAuto!).mockResolvedValue(mockResult)
    })

    it('runs assistant once and segmentAuto once with deduped prompts (max 4) and box, auto-selecting first candidate', async () => {
      const suggestion: PromptSuggestion = {
        target_description: 'Embroidered patch',
        scope: 'entire_patch',
        sam_prompt: 'embroidered patch',
        alternative_prompts: ['patch', 'embroidered patch', 'badge', 'logo', 'crest'],
        location_hint: '',
        needs_clarification: false,
        clarification_question: '',
        reason: 'clear patch',
        artwork_box: [100, 200, 300, 400],
      }
      vi.mocked(mockApiClient.suggestPrompt!).mockResolvedValue(suggestion)

      await useAppStore.getState().autoExtract()

      expect(useAppStore.getState().mode).toBe('text')
      expect(useAppStore.getState().prompt).toBe('embroidered patch')
      expect(useAppStore.getState().assistantBox).toEqual([100, 200, 300, 400])

      expect(mockApiClient.suggestPrompt).toHaveBeenCalledTimes(1)
      expect(mockApiClient.segment).not.toHaveBeenCalled()
      expect(mockApiClient.segmentAuto).toHaveBeenCalledTimes(1)
      expect(mockApiClient.segmentAuto).toHaveBeenCalledWith(
        expect.objectContaining({
          prompts: ['embroidered patch', 'patch', 'badge', 'logo'],
          artworkBox: [100, 200, 300, 400],
          scope: 'entire_patch',
        }),
        expect.any(AbortSignal),
      )
      // Automatically selects the FIRST candidate
      expect(useAppStore.getState().selectedCandidateId).toBe(10)
    })

    it('with null box segmentAuto is called without artwork_box', async () => {
      const suggestion: PromptSuggestion = {
        target_description: 'Embroidered patch',
        scope: 'entire_patch',
        sam_prompt: 'embroidered patch',
        alternative_prompts: ['patch'],
        location_hint: '',
        needs_clarification: false,
        clarification_question: '',
        reason: 'clear patch',
        artwork_box: null,
      }
      vi.mocked(mockApiClient.suggestPrompt!).mockResolvedValue(suggestion)

      await useAppStore.getState().autoExtract()

      expect(mockApiClient.segmentAuto).toHaveBeenCalledTimes(1)
      const callArg = vi.mocked(mockApiClient.segmentAuto!).mock.calls[0][0]
      expect(callArg.artworkBox).toBeUndefined()
      expect(callArg.scope).toBe('entire_patch')
    })

    it('leaves nothing selected when result has 0 candidates', async () => {
      const emptyResult: SegmentResult = {
        metadata: {
          prompt: 'embroidered patch',
          mode: 'auto',
          bbox_input: null,
          image_size: [800, 600],
          confidence_threshold: 0.35,
          crop_padding_px: 16,
          elapsed_ms: 50,
          num_candidates: 0,
          candidates: [],
        },
        candidates: [],
        zipBlob: new Blob(['']),
        dispose: vi.fn(),
      }
      vi.mocked(mockApiClient.segmentAuto!).mockResolvedValue(emptyResult)

      const suggestion: PromptSuggestion = {
        target_description: 'Embroidered patch',
        scope: 'entire_patch',
        sam_prompt: 'embroidered patch',
        alternative_prompts: [],
        location_hint: '',
        needs_clarification: false,
        clarification_question: '',
        reason: 'clear patch',
      }
      vi.mocked(mockApiClient.suggestPrompt!).mockResolvedValue(suggestion)

      await useAppStore.getState().autoExtract()

      expect(mockApiClient.segmentAuto).toHaveBeenCalledTimes(1)
      expect(useAppStore.getState().selectedCandidateId).toBeNull()
    })

    it('does not run segmentation when needs_clarification is true', async () => {
      const suggestion: PromptSuggestion = {
        target_description: 'Multiple patches',
        scope: 'unknown',
        sam_prompt: 'patch',
        alternative_prompts: [],
        location_hint: '',
        needs_clarification: true,
        clarification_question: 'Which patch?',
        reason: 'ambiguous',
      }
      vi.mocked(mockApiClient.suggestPrompt!).mockResolvedValue(suggestion)

      await useAppStore.getState().autoExtract()

      expect(mockApiClient.segmentAuto).not.toHaveBeenCalled()
      expect(mockApiClient.segment).not.toHaveBeenCalled()
      expect(useAppStore.getState().suggestion).toEqual(suggestion)
    })

    it('does not run segmentation when sam_prompt is empty', async () => {
      const suggestion: PromptSuggestion = {
        target_description: 'Empty',
        scope: 'unknown',
        sam_prompt: '',
        alternative_prompts: [],
        location_hint: '',
        needs_clarification: false,
        clarification_question: '',
        reason: '',
      }
      vi.mocked(mockApiClient.suggestPrompt!).mockResolvedValue(suggestion)

      await useAppStore.getState().autoExtract()

      expect(mockApiClient.segmentAuto).not.toHaveBeenCalled()
      expect(mockApiClient.segment).not.toHaveBeenCalled()
    })

    it('does not run segmentation on assistant error', async () => {
      vi.mocked(mockApiClient.suggestPrompt!).mockRejectedValue(
        new ApiError('server', 503, 'Unavailable'),
      )

      await useAppStore.getState().autoExtract()

      expect(mockApiClient.segmentAuto).not.toHaveBeenCalled()
      expect(mockApiClient.segment).not.toHaveBeenCalled()
      expect(useAppStore.getState().suggestStatus).toBe('error')
    })

    it('guards against re-entry while assistant or segmentation is running', async () => {
      // 1. While suggestStatus is loading
      useAppStore.setState({ suggestStatus: 'loading' })
      await useAppStore.getState().autoExtract()
      expect(mockApiClient.suggestPrompt).not.toHaveBeenCalled()
      expect(mockApiClient.segmentAuto).not.toHaveBeenCalled()
      expect(mockApiClient.segment).not.toHaveBeenCalled()

      // 2. While segmentStatus is loading
      useAppStore.setState({ suggestStatus: 'idle', segmentStatus: 'loading' })
      await useAppStore.getState().autoExtract()
      expect(mockApiClient.suggestPrompt).not.toHaveBeenCalled()
      expect(mockApiClient.segmentAuto).not.toHaveBeenCalled()
      expect(mockApiClient.segment).not.toHaveBeenCalled()
    })
  })

  describe('runSegmentation & cancelSegmentation', () => {
    beforeEach(() => {
      useAppStore.setState({
        image: {
          file: new File([''], 't.png', { type: 'image/png' }),
          url: 'blob:t',
          naturalWidth: 1000,
          naturalHeight: 1000,
        },
      })
    })

    it('validates prompt required for text mode', async () => {
      useAppStore.setState({ mode: 'text', prompt: '' })
      await useAppStore.getState().runSegmentation()
      expect(useAppStore.getState().segmentStatus).toBe('error')
      expect(useAppStore.getState().segmentError?.kind).toBe('validation')
    })

    it('validates box required for box mode', async () => {
      useAppStore.setState({ mode: 'box', box: null })
      await useAppStore.getState().runSegmentation()
      expect(useAppStore.getState().segmentStatus).toBe('error')
      expect(useAppStore.getState().segmentError?.kind).toBe('validation')
    })

    it('validates both prompt and box for text_box mode', async () => {
      useAppStore.setState({ mode: 'text_box', prompt: 'cat', box: null })
      await useAppStore.getState().runSegmentation()
      expect(useAppStore.getState().segmentStatus).toBe('error')

      useAppStore.setState({ mode: 'text_box', prompt: '', box: { x1: 0, y1: 0, x2: 100, y2: 100 } })
      await useAppStore.getState().runSegmentation()
      expect(useAppStore.getState().segmentStatus).toBe('error')
    })

    it('successfully runs segmentation and does not auto-select candidate', async () => {
      const mockResult: SegmentResult = {
        metadata: {
          prompt: 'flower',
          mode: 'text',
          bbox_input: null,
          image_size: [1000, 1000],
          confidence_threshold: 0.35,
          crop_padding_px: 12,
          elapsed_ms: 200,
          num_candidates: 2,
          candidates: [],
        },
        candidates: [],
        zipBlob: new Blob(),
        dispose: vi.fn(),
      }
      vi.mocked(mockApiClient.segment!).mockResolvedValue(mockResult)

      useAppStore.setState({ mode: 'text', prompt: 'flower' })
      await useAppStore.getState().runSegmentation()

      expect(useAppStore.getState().segmentStatus).toBe('success')
      expect(useAppStore.getState().result).toBe(mockResult)
      expect(useAppStore.getState().selectedCandidateId).toBeNull()
    })

    it('disposes previous result before running segmentation', async () => {
      const disposeSpy = vi.fn()
      const prevResult: SegmentResult = {
        metadata: {
          prompt: 'old',
          mode: 'text',
          bbox_input: null,
          image_size: [100, 100],
          confidence_threshold: 0.35,
          crop_padding_px: 12,
          elapsed_ms: 10,
          num_candidates: 0,
          candidates: [],
        },
        candidates: [],
        zipBlob: new Blob(),
        dispose: disposeSpy,
      }
      useAppStore.setState({ result: prevResult, mode: 'text', prompt: 'new prompt' })

      vi.mocked(mockApiClient.segment!).mockResolvedValue({
        metadata: { ...prevResult.metadata, prompt: 'new prompt' },
        candidates: [],
        zipBlob: new Blob(),
        dispose: vi.fn(),
      })

      await useAppStore.getState().runSegmentation()
      expect(disposeSpy).toHaveBeenCalled()
    })

    it('cancelSegmentation aborts in-flight request and returns to idle without error', async () => {
      let aborted = false
      vi.mocked(mockApiClient.segment!).mockImplementation((_req, signal) => {
        return new Promise((_, reject) => {
          signal?.addEventListener('abort', () => {
            aborted = true
            reject(new DOMException('The operation was aborted', 'AbortError'))
          })
        })
      })

      useAppStore.setState({ mode: 'text', prompt: 'test' })

      const promise = useAppStore.getState().runSegmentation()
      expect(useAppStore.getState().segmentStatus).toBe('loading')

      useAppStore.getState().cancelSegmentation()
      await promise

      expect(aborted).toBe(true)
      expect(useAppStore.getState().segmentStatus).toBe('idle')
      expect(useAppStore.getState().segmentError).toBeNull()
    })

    it('disposes late result when request is superseded while in flight', async () => {
      const disposeSpy = vi.fn()
      let resolveFirst: (res: SegmentResult) => void
      const firstPromise = new Promise<SegmentResult>((resolve) => {
        resolveFirst = resolve
      })

      vi.mocked(mockApiClient.segment!)
        .mockReturnValueOnce(firstPromise)
        .mockResolvedValueOnce({
          metadata: {
            prompt: 'second',
            mode: 'text',
            bbox_input: null,
            image_size: [1000, 1000],
            confidence_threshold: 0.35,
            crop_padding_px: 12,
            elapsed_ms: 10,
            num_candidates: 0,
            candidates: [],
          },
          candidates: [],
          zipBlob: new Blob(),
          dispose: vi.fn(),
        })

      useAppStore.setState({ mode: 'text', prompt: 'first' })
      const run1 = useAppStore.getState().runSegmentation()

      // Supersede with a second request
      useAppStore.setState({ prompt: 'second' })
      const run2 = useAppStore.getState().runSegmentation()

      // Now resolve the first request
      resolveFirst!({
        metadata: {
          prompt: 'first',
          mode: 'text',
          bbox_input: null,
          image_size: [1000, 1000],
          confidence_threshold: 0.35,
          crop_padding_px: 12,
          elapsed_ms: 10,
          num_candidates: 0,
          candidates: [],
        },
        candidates: [],
        zipBlob: new Blob(),
        dispose: disposeSpy,
      })

      await run1
      await run2

      // The late first result must have been disposed to prevent leaking URLs
      expect(disposeSpy).toHaveBeenCalledTimes(1)
      expect(useAppStore.getState().result?.metadata.prompt).toBe('second')
    })

    it('selectCandidate sets selectedCandidateId', () => {
      useAppStore.getState().selectCandidate(1)
      expect(useAppStore.getState().selectedCandidateId).toBe(1)
      useAppStore.getState().selectCandidate(null)
      expect(useAppStore.getState().selectedCandidateId).toBeNull()
    })
  })

  describe('getFullCutoutBlob', () => {
    it('returns null if there is no segment result or candidate not found', async () => {
      expect(await useAppStore.getState().getFullCutoutBlob(0)).toBeNull()

      useAppStore.setState({
        result: {
          metadata: {
            prompt: 'test',
            mode: 'text',
            bbox_input: null,
            image_size: [100, 100],
            confidence_threshold: 0.35,
            crop_padding_px: 12,
            elapsed_ms: 10,
            num_candidates: 0,
            candidates: [],
          },
          candidates: [],
          zipBlob: new Blob(),
          dispose: vi.fn(),
        },
      })
      expect(await useAppStore.getState().getFullCutoutBlob(99)).toBeNull()
    })

    it('returns candidate.blobs.cutout immediately if already present (full profile)', async () => {
      const existingCutout = new Blob(['full-cutout'], { type: 'image/png' })
      const candidate: CandidateAssets = {
        meta: {
          id: 0,
          score: 0.9,
          bbox_xyxy_px: [10, 10, 50, 50],
          mask_area_px: 1000,
          files: { cutout: 'candidate_00_cutout.png' },
        },
        urls: {},
        blobs: { cutout: existingCutout },
      }

      useAppStore.setState({
        result: {
          metadata: {
            prompt: 'test',
            mode: 'text',
            bbox_input: null,
            image_size: [1000, 800],
            confidence_threshold: 0.35,
            crop_padding_px: 12,
            elapsed_ms: 10,
            num_candidates: 1,
            candidates: [candidate.meta],
          },
          candidates: [candidate],
          zipBlob: new Blob(),
          dispose: vi.fn(),
        },
      })

      const blob = await useAppStore.getState().getFullCutoutBlob(0)
      expect(blob).toBe(existingCutout)
    })

    it('composes full cutout from cropBlob + cropBox when cutout is absent (lean profile), caches and disposes URL', async () => {
      const cropBlob = new Blob(['crop-bytes'], { type: 'image/png' })
      const composedBlob = new Blob(['composed-bytes'], { type: 'image/png' })
      const revokeSpy = vi.spyOn(URL, 'revokeObjectURL')
      vi.spyOn(URL, 'createObjectURL').mockReturnValue('blob:composed-url')

      const mockCanvas = {
        width: 1000,
        height: 800,
        getContext: vi.fn().mockReturnValue({ drawImage: vi.fn() }),
        convertToBlob: vi.fn().mockResolvedValue(composedBlob),
      }
      setCanvasFactory(() => mockCanvas as any)
      setImageBitmapLoader(vi.fn().mockResolvedValue({ close: vi.fn() }))

      const candidate: CandidateAssets = {
        meta: {
          id: 0,
          score: 0.9,
          bbox_xyxy_px: [100, 100, 400, 400],
          crop_box_xyxy_px: [88, 88, 412, 412],
          mask_area_px: 5000,
          files: { cutout_crop: 'candidate_00_cutout_crop.png' },
        },
        urls: {},
        blobs: { cutout_crop: cropBlob },
      }

      const origDispose = vi.fn()
      const resultObj = {
        metadata: {
          prompt: 'test',
          mode: 'text' as const,
          bbox_input: null,
          image_size: [1000, 800] as [number, number],
          confidence_threshold: 0.35,
          crop_padding_px: 12,
          export_profile: 'lean' as const,
          elapsed_ms: 10,
          num_candidates: 1,
          candidates: [candidate.meta],
        },
        candidates: [candidate],
        zipBlob: new Blob(),
        dispose: origDispose,
      }

      useAppStore.setState({ result: resultObj })

      // First call composes
      const blob1 = await useAppStore.getState().getFullCutoutBlob(0)
      expect(blob1).toBe(composedBlob)
      expect(candidate.blobs.cutout).toBe(composedBlob)
      expect(candidate.urls.cutout).toBe('blob:composed-url')

      // Second call returns cached without recomposing
      const blob2 = await useAppStore.getState().getFullCutoutBlob(0)
      expect(blob2).toBe(composedBlob)
      expect(mockCanvas.convertToBlob).toHaveBeenCalledTimes(1)

      // Disposing result revokes the composed cutout URL
      resultObj.dispose()
      expect(revokeSpy).toHaveBeenCalledWith('blob:composed-url')
      expect(origDispose).toHaveBeenCalledTimes(1)
    })
  })

  describe('postprocess slice', () => {
    const setupImageAndCandidate = () => {
      const imgFile = new File(['img-content'], 'patch.png', { type: 'image/png' })
      const origMaskBlob = new Blob(['mask-bytes'], { type: 'image/png' })
      const origCutoutBlob = new Blob(['cutout-bytes'], { type: 'image/png' })

      const candidate: CandidateAssets = {
        meta: {
          id: 1,
          score: 0.95,
          bbox_xyxy_px: [100, 100, 500, 500],
          crop_box_xyxy_px: [90, 90, 510, 510],
          mask_area_px: 160000,
          files: { mask: 'cand_01_mask.png', cutout: 'cand_01_cutout.png' },
        },
        urls: { mask: 'blob:orig-mask', cutout: 'blob:orig-cutout' },
        blobs: { mask: origMaskBlob, cutout: origCutoutBlob },
      }

      const result: SegmentResult = {
        metadata: {
          prompt: 'patch',
          mode: 'text',
          bbox_input: null,
          image_size: [800, 600],
          confidence_threshold: 0.35,
          crop_padding_px: 12,
          elapsed_ms: 15,
          num_candidates: 1,
          candidates: [candidate.meta],
        },
        candidates: [candidate],
        zipBlob: new Blob(),
        dispose: vi.fn(),
      }

      useAppStore.setState({
        image: { file: imgFile, url: 'blob:img', naturalWidth: 800, naturalHeight: 600 },
        result,
        selectedCandidateId: 1,
        postprocess: createDefaultPostprocess(1),
      })

      return { imgFile, candidate, result, origCutoutBlob }
    }

    it('defaults toggles to off, params to defaults, and exportVersion to original', () => {
      const { postprocess } = useAppStore.getState()
      expect(postprocess.refineEnabled).toBe(false)
      expect(postprocess.flattenEnabled).toBe(false)
      expect(postprocess.refineParams.erodeKernelPx).toBe(3)
      expect(postprocess.refineParams.dilateKernelPx).toBe(5)
      expect(postprocess.refineParams.cropPaddingPx).toBe(32)
      expect(postprocess.exportVersion).toBe('original')
      expect(postprocess.refinePreview).toBeNull()
      expect(postprocess.refined).toBeNull()
      expect(postprocess.flattenPreview).toBeNull()
      expect(postprocess.flattened).toBeNull()
    })

    it('preview, apply, and discard for refine edges without mutating original SAM cutout', async () => {
      const { origCutoutBlob, candidate } = setupImageAndCandidate()

      const mockMatteResult: MatteResult = {
        metadata: {
          operation: 'matte',
          image_size: [800, 600],
          crop_box_xyxy_px: [90, 90, 510, 510],
          files: {},
          warnings: [],
          elapsed_ms: 50,
          model_id: 'vitmatte',
          dtype: 'float32',
          device: 'cpu',
          trimap_params: {},
          crop_padding_px: 32,
        },
        urls: {
          original_mask: 'blob:orig-mask-crop',
          refined_alpha: 'blob:refined-alpha',
          refined_cutout: 'blob:refined-cutout',
        },
        blobs: {
          original_mask: new Blob(),
          refined_alpha: new Blob(),
          refined_cutout: new Blob(['refined-cutout']),
        },
        zipBlob: new Blob(),
        dispose: vi.fn(),
      }

      mockApiClient.postprocessMatte = vi.fn().mockResolvedValue(mockMatteResult)

      useAppStore.getState().setRefineEnabled(true)
      await useAppStore.getState().previewRefine()

      expect(mockApiClient.postprocessMatte).toHaveBeenCalledTimes(1)
      expect(useAppStore.getState().postprocess.refinePreview).toBe(mockMatteResult)
      expect(useAppStore.getState().postprocess.refined).toBeNull()

      // Original candidate cutout is untouched
      expect(candidate.blobs.cutout).toBe(origCutoutBlob)

      // Apply promotes preview to refined
      await useAppStore.getState().applyRefine()
      expect(useAppStore.getState().postprocess.refined).toBe(mockMatteResult)
      expect(useAppStore.getState().postprocess.refinePreview).toBeNull()
      expect(useAppStore.getState().postprocess.exportVersion).toBe('refined')

      // Discarding a new preview does not clear applied refined
      const secondPreview: MatteResult = { ...mockMatteResult, dispose: vi.fn() }
      useAppStore.setState((s) => ({ postprocess: { ...s.postprocess, refinePreview: secondPreview } }))

      useAppStore.getState().discardRefine()
      expect(secondPreview.dispose).toHaveBeenCalledTimes(1)
      expect(useAppStore.getState().postprocess.refined).toBe(mockMatteResult)
      expect(useAppStore.getState().postprocess.exportVersion).toBe('refined')
    })

    it('preview, apply, and discard for flatten artwork', async () => {
      setupImageAndCandidate()

      const mockDewarpResult: DewarpResult = {
        metadata: {
          operation: 'dewarp',
          mode: 'perspective',
          image_size: [800, 600],
          crop_box_xyxy_px: null,
          output_size: [400, 400],
          files: {},
          warnings: [],
          elapsed_ms: 30,
          interpolation: 'linear',
          geometry: {},
        },
        geometry: {},
        urls: {
          warped_rgb: 'blob:warped-rgb',
          warped_alpha: 'blob:warped-alpha',
          warped_cutout: 'blob:warped-cutout',
        },
        blobs: {
          warped_rgb: new Blob(['warped-rgb']),
          warped_alpha: new Blob(['warped-alpha']),
          warped_cutout: new Blob(['warped-cutout']),
        },
        zipBlob: new Blob(),
        dispose: vi.fn(),
      }

      mockApiClient.postprocessDewarp = vi.fn().mockResolvedValue(mockDewarpResult)

      useAppStore.getState().setFlattenMode('perspective')
      useAppStore.getState().setFlattenEnabled(true)

      // Fails client validation if < 4 points
      await useAppStore.getState().previewFlatten()
      expect(useAppStore.getState().postprocess.flattenStatus).toBe('error')
      expect(mockApiClient.postprocessDewarp).not.toHaveBeenCalled()

      // Add 4 points inside image bounds
      useAppStore.getState().addFlattenPoint([100, 100])
      useAppStore.getState().addFlattenPoint([500, 100])
      useAppStore.getState().addFlattenPoint([500, 500])
      useAppStore.getState().addFlattenPoint([100, 500])

      await useAppStore.getState().previewFlatten()
      expect(mockApiClient.postprocessDewarp).toHaveBeenCalledTimes(1)
      expect(useAppStore.getState().postprocess.flattenPreview).toBe(mockDewarpResult)

      // Apply promotes to flattened
      useAppStore.getState().applyFlatten()
      expect(useAppStore.getState().postprocess.flattened).toBe(mockDewarpResult)
      expect(useAppStore.getState().postprocess.flattenPreview).toBeNull()
      expect(useAppStore.getState().postprocess.exportVersion).toBe('flattened')
    })

    it('resets postprocess slice and disposes URLs on candidate change, new segmentation, or clearImage', async () => {
      setupImageAndCandidate()

      const disposeRefine = vi.fn()
      const disposeFlatten = vi.fn()

      useAppStore.setState((s) => ({
        postprocess: {
          ...s.postprocess,
          refined: { dispose: disposeRefine } as any,
          flattened: { dispose: disposeFlatten } as any,
          exportVersion: 'flattened',
          refineEnabled: true,
          flattenEnabled: true,
          flattenMode: 'tps',
          refineParams: { ...s.postprocess.refineParams, erodeKernelPx: 7 },
        },
      }))

      // Changing candidate resets slice and disposes, but keeps user preferences
      useAppStore.getState().selectCandidate(2)
      expect(disposeRefine).toHaveBeenCalledTimes(1)
      expect(disposeFlatten).toHaveBeenCalledTimes(1)
      expect(useAppStore.getState().postprocess.candidateId).toBe(2)
      expect(useAppStore.getState().postprocess.refined).toBeNull()
      expect(useAppStore.getState().postprocess.flattened).toBeNull()
      expect(useAppStore.getState().postprocess.exportVersion).toBe('original')
      expect(useAppStore.getState().postprocess.refineEnabled).toBe(true)
      expect(useAppStore.getState().postprocess.flattenEnabled).toBe(true)
      expect(useAppStore.getState().postprocess.flattenMode).toBe('tps')
      expect(useAppStore.getState().postprocess.refineParams.erodeKernelPx).toBe(7)

      // Clearing image resets slice to defaults
      const disposeRefine2 = vi.fn()
      useAppStore.setState((s) => ({
        postprocess: { ...s.postprocess, refined: { dispose: disposeRefine2 } as any },
      }))
      useAppStore.getState().clearImage()
      expect(disposeRefine2).toHaveBeenCalledTimes(1)
      expect(useAppStore.getState().postprocess.refined).toBeNull()
      expect(useAppStore.getState().postprocess.refineEnabled).toBe(false)
      expect(useAppStore.getState().postprocess.flattenEnabled).toBe(false)
      expect(useAppStore.getState().postprocess.flattenMode).toBe('auto')
    })

    it('ordering: flatten then refine sends warped_rgb and warped_alpha to refine', async () => {
      setupImageAndCandidate()

      const mockWarpedRgb = new Blob(['warped-rgb-data'])
      const mockWarpedAlpha = new Blob(['warped-alpha-data'])
      const mockFlattened: DewarpResult = {
        metadata: {
          operation: 'dewarp',
          mode: 'perspective',
          image_size: [800, 600],
          crop_box_xyxy_px: null,
          output_size: [400, 400],
          files: {},
          warnings: [],
          elapsed_ms: 30,
          interpolation: 'linear',
          geometry: {},
        },
        geometry: {},
        urls: { warped_rgb: 'blob:wrgb', warped_alpha: 'blob:walpha', warped_cutout: 'blob:wcut' },
        blobs: { warped_rgb: mockWarpedRgb, warped_alpha: mockWarpedAlpha, warped_cutout: new Blob() },
        zipBlob: new Blob(),
        dispose: vi.fn(),
      }

      useAppStore.setState((s) => ({
        postprocess: { ...s.postprocess, flattened: mockFlattened, exportVersion: 'flattened' },
      }))

      const mockMatteResult: MatteResult = {
        metadata: {
          operation: 'matte',
          image_size: [400, 400],
          crop_box_xyxy_px: [20, 20, 380, 380],
          files: {},
          warnings: [],
          elapsed_ms: 40,
          model_id: 'vitmatte',
          dtype: 'float32',
          device: 'cpu',
          trimap_params: {},
          crop_padding_px: 32,
        },
        urls: { original_mask: 'm', refined_alpha: 'a', refined_cutout: 'c' },
        blobs: {
          original_mask: new Blob(),
          refined_alpha: new Blob(['matted-alpha']),
          refined_cutout: new Blob(['matted-cutout']),
        },
        zipBlob: new Blob(),
        dispose: vi.fn(),
      }

      mockApiClient.postprocessMatte = vi.fn().mockResolvedValue(mockMatteResult)

      // Mock canvas for full cutout composition
      const composedBlob = new Blob(['composed-matted-cutout'])
      setCanvasFactory(() => ({
        width: 400,
        height: 400,
        getContext: vi.fn().mockReturnValue({ drawImage: vi.fn(), fillRect: vi.fn() }),
        convertToBlob: vi.fn().mockResolvedValue(composedBlob),
      } as any))
      setImageBitmapLoader(vi.fn().mockResolvedValue({ close: vi.fn() }))

      await useAppStore.getState().previewRefine()

      // Confirms postprocessMatte received the warped RGB and warped Alpha
      expect(mockApiClient.postprocessMatte).toHaveBeenCalledWith(
        expect.objectContaining({
          image: mockWarpedRgb,
          mask: mockWarpedAlpha,
        }),
      )

      const oldFlattened = useAppStore.getState().postprocess.flattened!
      const oldCutoutBlob = oldFlattened.blobs.warped_cutout
      const oldCutoutUrl = oldFlattened.urls.warped_cutout

      // Apply updates flattened version to carry matted alpha
      await useAppStore.getState().applyRefine()
      expect(useAppStore.getState().postprocess.exportVersion).toBe('flattened')
      const newFlattened = useAppStore.getState().postprocess.flattened!
      expect(newFlattened).not.toBe(oldFlattened)
      expect(newFlattened.blobs.warped_cutout).toBe(composedBlob)
      // Old object was not mutated
      expect(oldFlattened.blobs.warped_cutout).toBe(oldCutoutBlob)
      expect(oldFlattened.urls.warped_cutout).toBe(oldCutoutUrl)
    })

    it('creates a new flattened reference and does not mutate the old object when applying refine on flattened', async () => {
      setupImageAndCandidate()

      const oldDispose = vi.fn()
      const origCutoutBlob = new Blob(['orig-warped-cutout'])
      const origAlphaBlob = new Blob(['orig-warped-alpha'])
      const origCutoutUrl = 'blob:orig-cutout'
      const origAlphaUrl = 'blob:orig-alpha'

      const existingFlattened: DewarpResult = {
        metadata: {
          operation: 'dewarp',
          mode: 'perspective',
          image_size: [400, 300],
          output_size: [400, 300],
          elapsed_ms: 15,
          warnings: [],
          files: {},
          interpolation: 'linear',
          geometry: {},
        },
        geometry: {},
        blobs: {
          warped_rgb: new Blob(['warped-rgb']),
          warped_alpha: origAlphaBlob,
          warped_cutout: origCutoutBlob,
        },
        urls: {
          warped_rgb: 'blob:warped-rgb',
          warped_alpha: origAlphaUrl,
          warped_cutout: origCutoutUrl,
        },
        zipBlob: new Blob(),
        dispose: oldDispose,
      }

      const mockMattePreview: MatteResult = {
        metadata: {
          operation: 'matte',
          image_size: [400, 300],
          crop_box_xyxy_px: [0, 0, 400, 300],
          files: {},
          warnings: [],
          elapsed_ms: 25,
          model_id: 'vitmatte-s',
          dtype: 'fp32',
          device: 'cpu',
          trimap_params: {},
          crop_padding_px: 32,
        },
        urls: { original_mask: 'm', refined_alpha: 'a', refined_cutout: 'c' },
        blobs: {
          original_mask: new Blob(),
          refined_alpha: new Blob(['new-refined-alpha']),
          refined_cutout: new Blob(['new-refined-cutout']),
        },
        zipBlob: new Blob(),
        dispose: vi.fn(),
      }

      useAppStore.setState((s) => ({
        postprocess: {
          ...s.postprocess,
          flattened: existingFlattened,
          refinePreview: mockMattePreview,
          refineStatus: 'idle',
        },
      }))

      const composedCutoutBlob = new Blob(['composed-refined-cutout'])
      const composedAlphaBlob = new Blob(['composed-refined-alpha'])
      let callCount = 0
      setCanvasFactory(() => ({
        width: 400,
        height: 300,
        getContext: vi.fn().mockReturnValue({ drawImage: vi.fn(), fillRect: vi.fn() }),
        convertToBlob: vi.fn().mockImplementation(() => {
          callCount++
          return Promise.resolve(callCount === 1 ? composedCutoutBlob : composedAlphaBlob)
        }),
      } as any))
      setImageBitmapLoader(vi.fn().mockResolvedValue({ close: vi.fn() }))

      const beforeFlattened = useAppStore.getState().postprocess.flattened!
      await useAppStore.getState().applyRefine()

      const afterFlattened = useAppStore.getState().postprocess.flattened!
      // New object reference
      expect(afterFlattened).not.toBe(beforeFlattened)
      expect(afterFlattened.blobs.warped_cutout).toBe(composedCutoutBlob)
      expect(afterFlattened.blobs.warped_alpha).toBe(composedAlphaBlob)

      // Old object reference is completely unchanged
      expect(beforeFlattened.blobs.warped_cutout).toBe(origCutoutBlob)
      expect(beforeFlattened.blobs.warped_alpha).toBe(origAlphaBlob)
      expect(beforeFlattened.urls.warped_cutout).toBe(origCutoutUrl)
      expect(beforeFlattened.urls.warped_alpha).toBe(origAlphaUrl)
      expect(beforeFlattened.dispose).toBe(oldDispose)

      // Disposing the new flattened calls the old dispose too
      afterFlattened.dispose()
      expect(oldDispose).toHaveBeenCalledTimes(1)
    })

    it('catches composition failure in applyRefine, sets error state, and keeps previous versions', async () => {
      setupImageAndCandidate()

      const existingFlattened: DewarpResult = {
        metadata: {
          operation: 'dewarp',
          mode: 'perspective',
          image_size: [400, 300],
          output_size: [400, 300],
          elapsed_ms: 15,
          warnings: [],
          files: {},
          interpolation: 'linear',
          geometry: {},
        },
        geometry: {},
        blobs: {
          warped_rgb: new Blob(['warped-rgb']),
          warped_alpha: new Blob(['warped-alpha']),
          warped_cutout: new Blob(['warped-cutout']),
        },
        urls: {
          warped_rgb: 'blob:warped-rgb',
          warped_alpha: 'blob:warped-alpha',
          warped_cutout: 'blob:warped-cutout',
        },
        zipBlob: new Blob(),
        dispose: vi.fn(),
      }

      const mockMattePreview: MatteResult = {
        metadata: {
          operation: 'matte',
          image_size: [400, 300],
          crop_box_xyxy_px: [0, 0, 400, 300],
          files: {},
          warnings: [],
          elapsed_ms: 25,
          model_id: 'vitmatte-s',
          dtype: 'fp32',
          device: 'cpu',
          trimap_params: {},
          crop_padding_px: 32,
        },
        urls: { original_mask: 'm', refined_alpha: 'a', refined_cutout: 'c' },
        blobs: {
          original_mask: new Blob(),
          refined_alpha: new Blob(['new-refined-alpha']),
          refined_cutout: new Blob(['new-refined-cutout']),
        },
        zipBlob: new Blob(),
        dispose: vi.fn(),
      }

      useAppStore.setState((s) => ({
        postprocess: {
          ...s.postprocess,
          flattened: existingFlattened,
          refinePreview: mockMattePreview,
          refineStatus: 'idle',
        },
      }))

      // Force canvas composition to reject
      setCanvasFactory(() => ({
        width: 400,
        height: 300,
        getContext: vi.fn().mockReturnValue({ drawImage: vi.fn(), fillRect: vi.fn() }),
        convertToBlob: vi.fn().mockRejectedValue(new Error('Out of memory composition failure')),
      } as any))
      setImageBitmapLoader(vi.fn().mockResolvedValue({ close: vi.fn() }))

      // applyRefine should NOT reject
      await expect(useAppStore.getState().applyRefine()).resolves.toBeUndefined()

      // Error state captured
      const state = useAppStore.getState().postprocess
      expect(state.refineStatus).toBe('error')
      expect(state.refineError?.detail).toContain('Out of memory composition failure')

      // Previous version preserved
      expect(state.flattened).toBe(existingFlattened)
      expect(state.flattened?.blobs.warped_cutout).toBe(existingFlattened.blobs.warped_cutout)
    })

    it('keeps previous versions on error and falls back exportVersion', async () => {
      setupImageAndCandidate()

      const previousRefined: MatteResult = {
        metadata: {
          operation: 'matte',
          image_size: [800, 600],
          crop_box_xyxy_px: [100, 100, 300, 300],
          files: {},
          warnings: [],
          elapsed_ms: 20,
          model_id: 'v1',
          dtype: 'f32',
          device: 'cpu',
          trimap_params: {},
          crop_padding_px: 32,
        },
        urls: { original_mask: '1', refined_alpha: '2', refined_cutout: '3' },
        blobs: { original_mask: new Blob(), refined_alpha: new Blob(), refined_cutout: new Blob() },
        zipBlob: new Blob(),
        dispose: vi.fn(),
      }

      useAppStore.setState((s) => ({
        postprocess: { ...s.postprocess, refined: previousRefined, exportVersion: 'refined' },
      }))

      mockApiClient.postprocessMatte = vi.fn().mockRejectedValue(new ApiError('out_of_memory', 507, 'GPU OOM'))

      await useAppStore.getState().previewRefine()

      // Keeps previous applied refined version on error
      expect(useAppStore.getState().postprocess.refineStatus).toBe('error')
      expect(useAppStore.getState().postprocess.refineError?.kind).toBe('out_of_memory')
      expect(useAppStore.getState().postprocess.refined).toBe(previousRefined)

      // exportVersion fallback if chosen one is gone
      useAppStore.setState((s) => ({ postprocess: { ...s.postprocess, refined: null } }))
      useAppStore.getState().setExportVersion('refined')
      expect(useAppStore.getState().postprocess.exportVersion).toBe('original')
    })

    describe('automatic flatten & candidate workflows (W5-B)', () => {
      const setupTwoCandidates = () => {
        const imgFile = new File(['img-content'], 'patch.png', { type: 'image/png' })
        const origMaskBlob1 = new Blob(['mask-1'], { type: 'image/png' })
        const origCutoutBlob1 = new Blob(['cutout-1'], { type: 'image/png' })
        const origMaskBlob2 = new Blob(['mask-2'], { type: 'image/png' })
        const origCutoutBlob2 = new Blob(['cutout-2'], { type: 'image/png' })

        const cand1: CandidateAssets = {
          meta: {
            id: 1,
            score: 0.95,
            bbox_xyxy_px: [100, 100, 500, 500],
            crop_box_xyxy_px: [90, 90, 510, 510],
            mask_area_px: 160000,
            files: { mask: 'cand_01_mask.png', cutout: 'cand_01_cutout.png' },
          },
          urls: { mask: 'blob:mask-1', cutout: 'blob:cutout-1' },
          blobs: { mask: origMaskBlob1, cutout: origCutoutBlob1 },
        }

        const cand2: CandidateAssets = {
          meta: {
            id: 2,
            score: 0.90,
            bbox_xyxy_px: [150, 150, 450, 450],
            crop_box_xyxy_px: [140, 140, 460, 460],
            mask_area_px: 90000,
            files: { mask: 'cand_02_mask.png', cutout: 'cand_02_cutout.png' },
          },
          urls: { mask: 'blob:mask-2', cutout: 'blob:cutout-2' },
          blobs: { mask: origMaskBlob2, cutout: origCutoutBlob2 },
        }

        const result: SegmentResult = {
          metadata: {
            prompt: 'patch',
            mode: 'text',
            bbox_input: null,
            image_size: [800, 600],
            confidence_threshold: 0.35,
            crop_padding_px: 12,
            elapsed_ms: 15,
            num_candidates: 2,
            candidates: [cand1.meta, cand2.meta],
          },
          candidates: [cand1, cand2],
          zipBlob: new Blob(),
          dispose: vi.fn(),
        }

        useAppStore.setState({
          image: { file: imgFile, url: 'blob:img', naturalWidth: 800, naturalHeight: 600 },
          result,
          selectedCandidateId: 1,
          postprocess: createDefaultPostprocess(1),
        })

        const mockDewarpResult: DewarpResult = {
          metadata: {
            operation: 'dewarp',
            mode: 'auto_perspective',
            image_size: [800, 600],
            crop_box_xyxy_px: null,
            output_size: [400, 400],
            files: {},
            warnings: [],
            elapsed_ms: 30,
            interpolation: 'linear',
            geometry: {},
            auto_detection: {
              method: 'approx_poly',
              rectangularity: 0.98,
              warnings: [],
              source_points: [[100, 100], [500, 100], [500, 500], [100, 500]],
            },
          },
          geometry: {},
          auto_detection: {
            method: 'approx_poly',
            rectangularity: 0.98,
            warnings: [],
            source_points: [[100, 100], [500, 100], [500, 500], [100, 500]],
          },
          urls: {
            warped_rgb: 'blob:wrgb',
            warped_alpha: 'blob:walpha',
            warped_cutout: 'blob:wcut',
          },
          blobs: {
            warped_rgb: new Blob(['wrgb']),
            warped_alpha: new Blob(['walpha']),
            warped_cutout: new Blob(['wcut']),
          },
          zipBlob: new Blob(),
          dispose: vi.fn(),
        }

        mockApiClient.postprocessDewarp = vi.fn().mockResolvedValue(mockDewarpResult)

        return { cand1, cand2, mockDewarpResult }
      }

      it('auto-trigger fires on candidate select when toggle on + auto mode', async () => {
        const { mockDewarpResult } = setupTwoCandidates()
        useAppStore.getState().setFlattenEnabled(true)
        useAppStore.getState().setFlattenMode('auto')

        vi.mocked(mockApiClient.postprocessDewarp!).mockClear()

        // Select candidate 2 -> should auto-trigger previewFlatten
        useAppStore.getState().selectCandidate(2)

        expect(mockApiClient.postprocessDewarp).toHaveBeenCalledTimes(1)
        expect(mockApiClient.postprocessDewarp).toHaveBeenCalledWith(
          expect.objectContaining({
            mode: 'auto_perspective',
          }),
          expect.any(AbortSignal),
        )

        // Wait for previewFlatten to settle
        await Promise.resolve()
        const state = useAppStore.getState().postprocess
        expect(state.candidateId).toBe(2)
        expect(state.points.source).toEqual([[100, 100], [500, 100], [500, 500], [100, 500]])
        expect(state.autoDetection?.method).toBe('approx_poly')
        expect(state.flattenPreview).toBe(mockDewarpResult)
      })

      it('does not fire auto-trigger when toggle off or mode != auto', () => {
        setupTwoCandidates()
        vi.mocked(mockApiClient.postprocessDewarp!).mockClear()

        // Toggle off
        useAppStore.getState().setFlattenEnabled(false)
        useAppStore.getState().setFlattenMode('auto')
        useAppStore.getState().selectCandidate(2)
        expect(mockApiClient.postprocessDewarp).not.toHaveBeenCalled()

        // Mode != auto (perspective)
        useAppStore.getState().setFlattenMode('perspective')
        useAppStore.getState().setFlattenEnabled(true)
        vi.mocked(mockApiClient.postprocessDewarp!).mockClear()
        useAppStore.getState().selectCandidate(1)
        expect(mockApiClient.postprocessDewarp).not.toHaveBeenCalled()
      })

      it('preferences persist across candidate change and new segmentation', async () => {
        setupTwoCandidates()

        useAppStore.getState().setRefineEnabled(true)
        useAppStore.getState().setFlattenEnabled(true)
        useAppStore.getState().setFlattenMode('perspective')
        useAppStore.getState().setRefineParams({ erodeKernelPx: 9 })

        // Change candidate
        useAppStore.getState().selectCandidate(2)
        let pp = useAppStore.getState().postprocess
        expect(pp.refineEnabled).toBe(true)
        expect(pp.flattenEnabled).toBe(true)
        expect(pp.flattenMode).toBe('perspective')
        expect(pp.refineParams.erodeKernelPx).toBe(9)

        // New segmentation
        vi.mocked(mockApiClient.segment!).mockResolvedValue({
          metadata: {
            prompt: 'patch',
            mode: 'text',
            bbox_input: null,
            image_size: [800, 600],
            confidence_threshold: 0.35,
            crop_padding_px: 12,
            elapsed_ms: 10,
            num_candidates: 0,
            candidates: [],
          },
          candidates: [],
          zipBlob: new Blob(),
          dispose: vi.fn(),
        })

        await useAppStore.getState().runSegmentation()
        pp = useAppStore.getState().postprocess
        expect(pp.refineEnabled).toBe(true)
        expect(pp.flattenEnabled).toBe(true)
        expect(pp.flattenMode).toBe('perspective')
        expect(pp.refineParams.erodeKernelPx).toBe(9)
      })

      it('stale response ignored + disposed when candidate changes mid-flight', async () => {
        setupTwoCandidates()
        useAppStore.getState().setFlattenEnabled(true)
        useAppStore.getState().setFlattenMode('auto')

        let resolveCand1: (res: DewarpResult) => void
        const cand1Promise = new Promise<DewarpResult>((resolve) => {
          resolveCand1 = resolve
        })

        const cand1Dispose = vi.fn()
        const cand1Result: DewarpResult = {
          metadata: {
            operation: 'dewarp',
            mode: 'auto_perspective',
            image_size: [800, 600],
            crop_box_xyxy_px: null,
            output_size: [400, 400],
            files: {},
            warnings: [],
            elapsed_ms: 30,
            interpolation: 'linear',
            geometry: {},
          },
          geometry: {},
          urls: { warped_rgb: '1', warped_alpha: '2', warped_cutout: '3' },
          blobs: { warped_rgb: new Blob(), warped_alpha: new Blob(), warped_cutout: new Blob() },
          zipBlob: new Blob(),
          dispose: cand1Dispose,
        }

        vi.mocked(mockApiClient.postprocessDewarp!)
          .mockReturnValueOnce(cand1Promise)
          .mockResolvedValueOnce({
            metadata: {
              operation: 'dewarp',
              mode: 'auto_perspective',
              image_size: [800, 600],
              crop_box_xyxy_px: null,
              output_size: [400, 400],
              files: {},
              warnings: [],
              elapsed_ms: 30,
              interpolation: 'linear',
              geometry: {},
            },
            geometry: {},
            urls: { warped_rgb: 'cand2', warped_alpha: 'cand2', warped_cutout: 'cand2' },
            blobs: { warped_rgb: new Blob(), warped_alpha: new Blob(), warped_cutout: new Blob() },
            zipBlob: new Blob(),
            dispose: vi.fn(),
          })

        // Trigger for candidate 1
        const p1 = useAppStore.getState().previewFlatten()

        // Switch to candidate 2 mid-flight
        useAppStore.getState().selectCandidate(2)

        // Resolve candidate 1
        resolveCand1!(cand1Result)
        await p1

        // Stale result for candidate 1 must be disposed and not applied
        expect(cand1Dispose).toHaveBeenCalledTimes(1)
        expect(useAppStore.getState().postprocess.candidateId).toBe(2)
      })

      it('abort does not produce an error', async () => {
        setupTwoCandidates()
        useAppStore.getState().setFlattenEnabled(true)
        useAppStore.getState().setFlattenMode('auto')

        // Mock fetch that throws AbortError
        vi.mocked(mockApiClient.postprocessDewarp!).mockImplementation(
          () =>
            new Promise((_, reject) => {
              const err = new DOMException('The operation was aborted', 'AbortError')
              reject(err)
            }),
        )

        await useAppStore.getState().previewFlatten()

        const state = useAppStore.getState().postprocess
        expect(state.flattenStatus).not.toBe('error')
        expect(state.flattenError).toBeNull()
      })

      it('manual CCW clicks become clockwise', () => {
        setupTwoCandidates()
        useAppStore.getState().setFlattenMode('perspective')

        // Add 4 points in counter-clockwise order: TL -> BL -> BR -> TR
        useAppStore.getState().addFlattenPoint([100, 100])
        useAppStore.getState().addFlattenPoint([100, 400])
        useAppStore.getState().addFlattenPoint([400, 400])
        useAppStore.getState().addFlattenPoint([400, 100])

        const pts = useAppStore.getState().postprocess.points.source
        expect(pts).toEqual([
          [100, 100], // TL
          [400, 100], // TR
          [400, 400], // BR
          [100, 400], // BL
        ])
      })

      it('non-convex blocks preview', async () => {
        setupTwoCandidates()
        useAppStore.getState().setFlattenMode('perspective')
        vi.mocked(mockApiClient.postprocessDewarp!).mockClear()

        // Place concave quad
        useAppStore.setState((s) => ({
          postprocess: {
            ...s.postprocess,
            points: {
              source: [
                [100, 100],
                [400, 100],
                [150, 150], // concave
                [100, 400],
              ],
              target: [],
            },
          },
        }))

        await useAppStore.getState().previewFlatten()

        expect(useAppStore.getState().postprocess.flattenStatus).toBe('error')
        expect(useAppStore.getState().postprocess.flattenError?.kind).toBe('validation')
        expect(mockApiClient.postprocessDewarp).not.toHaveBeenCalled()
      })

      it('rotate 90 cycles start and re-previews', async () => {
        const { mockDewarpResult } = setupTwoCandidates()
        useAppStore.getState().setFlattenMode('perspective')

        const initialPoints: [number, number][] = [
          [100, 100], // TL
          [400, 100], // TR
          [400, 400], // BR
          [100, 400], // BL
        ]

        useAppStore.setState((s) => ({
          postprocess: {
            ...s.postprocess,
            points: { source: initialPoints, target: [] },
            flattenPreview: mockDewarpResult,
          },
        }))

        vi.mocked(mockApiClient.postprocessDewarp!).mockClear()

        await useAppStore.getState().rotateFlattenPoints()

        // Rotated by 1: TR -> BR -> BL -> TL
        expect(useAppStore.getState().postprocess.points.source).toEqual([
          [400, 100],
          [400, 400],
          [100, 400],
          [100, 100],
        ])

        // Re-previewed with rotated points
        expect(mockApiClient.postprocessDewarp).toHaveBeenCalledWith(
          expect.objectContaining({
            mode: 'perspective',
            sourcePoints: [
              [400, 100],
              [400, 400],
              [100, 400],
              [100, 100],
            ],
          }),
          expect.any(AbortSignal),
        )
      })

      it('drag after auto switches next preview to perspective with edited points', async () => {
        setupTwoCandidates()
        useAppStore.getState().setFlattenMode('auto')

        // First preview in auto mode
        await useAppStore.getState().previewFlatten()
        expect(useAppStore.getState().postprocess.pointsEdited).toBe(false)
        expect(mockApiClient.postprocessDewarp).toHaveBeenLastCalledWith(
          expect.objectContaining({ mode: 'auto_perspective' }),
          expect.any(AbortSignal),
        )

        // User drags a corner
        const editedPoints: [number, number][] = [
          [110, 110],
          [500, 100],
          [500, 500],
          [100, 500],
        ]
        useAppStore.getState().setFlattenPoints({ source: editedPoints })
        expect(useAppStore.getState().postprocess.pointsEdited).toBe(true)

        // Next preview sends perspective mode with edited points
        await useAppStore.getState().previewFlatten()
        expect(mockApiClient.postprocessDewarp).toHaveBeenLastCalledWith(
          expect.objectContaining({
            mode: 'perspective',
            sourcePoints: editedPoints,
          }),
          expect.any(AbortSignal),
        )

        // "Dò lại" resets to auto request
        await useAppStore.getState().redetectAutoQuad()
        expect(useAppStore.getState().postprocess.pointsEdited).toBe(false)
        expect(mockApiClient.postprocessDewarp).toHaveBeenLastCalledWith(
          expect.objectContaining({ mode: 'auto_perspective' }),
          expect.any(AbortSignal),
        )
      })

      it('422 auto error keeps previous versions', async () => {
        setupTwoCandidates()
        useAppStore.getState().setFlattenEnabled(true)
        useAppStore.getState().setFlattenMode('auto')

        vi.mocked(mockApiClient.postprocessDewarp!).mockRejectedValue(
          new ApiError('validation', 422, 'mask too small for automatic quad detection (need >= 64 px)'),
        )

        await useAppStore.getState().previewFlatten()

        const state = useAppStore.getState().postprocess
        expect(state.flattenStatus).toBe('error')
        expect(state.flattenError?.status).toBe(422)
        expect(state.flattenError?.detail).toContain('mask too small')
        expect(state.exportVersion).toBe('original')
        expect(state.flattenPreview).toBeNull()
      })
    })
  })
})
