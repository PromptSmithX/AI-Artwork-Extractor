import { render, screen, fireEvent } from '@testing-library/react'
import { describe, it, expect, beforeEach, vi } from 'vitest'
import { PostprocessPanel } from './PostprocessPanel'
import { ToastProvider } from '../../components/Toast'
import { useAppStore, createDefaultPostprocess } from '../../state/store'

describe('PostprocessPanel', () => {
  beforeEach(() => {
    useAppStore.setState({
      health: {
        status: 'ok',
        gpu: 'T4',
        sam3_loaded: true,
        qwen_loaded: true,
        prompt_assistant_available: true,
        busy: false,
        matting_enabled: true,
        matting_loaded: true,
        dewarp_available: true,
      },
      image: {
        file: new File(['img'], 'product.png', { type: 'image/png' }),
        url: 'blob:img',
        naturalWidth: 800,
        naturalHeight: 600,
      },
      result: {
        metadata: {
          prompt: 'patch',
          mode: 'text',
          bbox_input: null,
          image_size: [800, 600],
          confidence_threshold: 0.35,
          crop_padding_px: 12,
          elapsed_ms: 10,
          num_candidates: 1,
          candidates: [{
            id: 0,
            score: 0.9,
            bbox_xyxy_px: [100, 100, 300, 300],
            crop_box_xyxy_px: [90, 90, 310, 310],
            mask_area_px: 40000,
            files: { mask: 'mask.png' },
          }],
        },
        candidates: [{
          meta: {
            id: 0,
            score: 0.9,
            bbox_xyxy_px: [100, 100, 300, 300],
            crop_box_xyxy_px: [90, 90, 310, 310],
            mask_area_px: 40000,
            files: { mask: 'mask.png' },
          },
          urls: { mask: 'blob:mask' },
          blobs: { mask: new Blob() },
        }],
        zipBlob: new Blob(),
        dispose: vi.fn(),
      },
      selectedCandidateId: null,
      postprocess: createDefaultPostprocess(null),
    })
  })

  it('is hidden when no candidate is selected', () => {
    const { container } = render(
      <ToastProvider>
        <PostprocessPanel />
      </ToastProvider>,
    )
    expect(container.firstChild).toBeNull()
  })

  it('renders when a candidate is selected', () => {
    useAppStore.setState({ selectedCandidateId: 0 })
    render(
      <ToastProvider>
        <PostprocessPanel />
      </ToastProvider>,
    )

    expect(screen.getByTestId('postprocess-panel')).toBeInTheDocument()
    expect(screen.getByText('HẬU XỬ LÝ (POST-PROCESS)')).toBeInTheDocument()
    expect(screen.getByText('Refine edges')).toBeInTheDocument()
    expect(screen.getByText('Flatten artwork')).toBeInTheDocument()
  })

  it('disables refine edges when matting_enabled is false on server', () => {
    useAppStore.setState({
      selectedCandidateId: 0,
      health: {
        status: 'ok',
        gpu: null,
        sam3_loaded: true,
        qwen_loaded: false,
        prompt_assistant_available: false,
        busy: false,
        matting_enabled: false,
      },
    })

    render(
      <ToastProvider>
        <PostprocessPanel />
      </ToastProvider>,
    )

    const checkbox = screen.getByRole('checkbox', { name: /Refine edges/i })
    expect(checkbox).toBeDisabled()
    expect(screen.getByText(/Edge refinement \(ViTMatte\) is disabled on this server/i)).toBeInTheDocument()
  })

  it('TPS grid seeding sets 3x3 points over candidate bbox and default outputSize', () => {
    useAppStore.setState({ selectedCandidateId: 0 })
    useAppStore.getState().setFlattenEnabled(true)
    useAppStore.getState().setFlattenMode('tps')

    render(
      <ToastProvider>
        <PostprocessPanel />
      </ToastProvider>,
    )

    const gridBtn = screen.getByRole('button', { name: /Lưới \(3×3 Grid\)/i })
    fireEvent.click(gridBtn)

    const { postprocess } = useAppStore.getState()
    expect(postprocess.points.source).toHaveLength(9)
    expect(postprocess.points.target).toHaveLength(9)
    expect(postprocess.outputSize).toEqual([200, 200])
  })
})
