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

  it('renders 3 flatten mode options: Auto, Perspective, Mesh (TPS)', () => {
    useAppStore.setState({ selectedCandidateId: 0 })
    useAppStore.getState().setFlattenEnabled(true)

    render(
      <ToastProvider>
        <PostprocessPanel />
      </ToastProvider>,
    )

    expect(screen.getByRole('radio', { name: 'Auto' })).toBeInTheDocument()
    expect(screen.getByRole('radio', { name: 'Perspective' })).toBeInTheDocument()
    expect(screen.getByRole('radio', { name: 'Mesh (TPS)' })).toBeInTheDocument()
    expect(
      screen.getByText(/Tự dò 4 góc từ mask của candidate \(phù hợp patch\/badge phẳng bị chụp nghiêng\)\. Kiểm tra preview rồi bấm Apply\./i),
    ).toBeInTheDocument()
  })

  it('renders auto badge and warnings when autoDetection is present', () => {
    useAppStore.setState({
      selectedCandidateId: 0,
      postprocess: {
        ...createDefaultPostprocess(0),
        flattenEnabled: true,
        flattenMode: 'auto',
        autoDetection: {
          method: 'approx_poly',
          rectangularity: 0.97,
          warnings: ['shape is not a clear quadrilateral; result is mostly a rotation/deskew - adjust the corners or use Mesh (TPS)'],
          source_points: [[10, 10], [100, 10], [100, 100], [10, 100]],
        },
      },
    })

    render(
      <ToastProvider>
        <PostprocessPanel />
      </ToastProvider>,
    )

    expect(screen.getByTestId('auto-detection-badge')).toHaveTextContent('Tự dò: approx_poly · 97%')
    expect(screen.getByTestId('auto-detection-warning')).toHaveTextContent(
      'shape is not a clear quadrilateral; result is mostly a rotation/deskew - adjust the corners or use Mesh (TPS)',
    )
  })

  it('disables Preview flatten and shows inline warning for concave quad', () => {
    useAppStore.setState({
      selectedCandidateId: 0,
      postprocess: {
        ...createDefaultPostprocess(0),
        flattenEnabled: true,
        flattenMode: 'perspective',
        points: {
          source: [
            [100, 100],
            [400, 100],
            [150, 150], // reflex vertex makes quad concave
            [100, 300],
          ],
          target: [],
        },
      },
    })

    render(
      <ToastProvider>
        <PostprocessPanel />
      </ToastProvider>,
    )

    expect(
      screen.getByText('4 góc tạo thành hình lõm/suy biến — hãy kéo lại góc'),
    ).toBeInTheDocument()
    const previewBtn = screen.getByRole('button', { name: /Preview flatten/i })
    expect(previewBtn).toBeDisabled()
  })

  it('renders Xoay 90° and Dò lại buttons in the right modes', () => {
    useAppStore.setState({ selectedCandidateId: 0 })
    useAppStore.getState().setFlattenEnabled(true)
    useAppStore.getState().setFlattenMode('auto')

    const { rerender } = render(
      <ToastProvider>
        <PostprocessPanel />
      </ToastProvider>,
    )

    // In Auto mode: both Xoay 90° and Dò lại are present
    expect(screen.getByRole('button', { name: 'Xoay 90°' })).toBeInTheDocument()
    expect(screen.getByRole('button', { name: 'Dò lại' })).toBeInTheDocument()

    // In Perspective mode: Xoay 90° is present, Dò lại is NOT
    useAppStore.getState().setFlattenMode('perspective')
    rerender(
      <ToastProvider>
        <PostprocessPanel />
      </ToastProvider>,
    )
    expect(screen.getByRole('button', { name: 'Xoay 90°' })).toBeInTheDocument()
    expect(screen.queryByRole('button', { name: 'Dò lại' })).toBeNull()

    // In TPS mode: neither is present
    useAppStore.getState().setFlattenMode('tps')
    rerender(
      <ToastProvider>
        <PostprocessPanel />
      </ToastProvider>,
    )
    expect(screen.queryByRole('button', { name: 'Xoay 90°' })).toBeNull()
    expect(screen.queryByRole('button', { name: 'Dò lại' })).toBeNull()
  })
})
