import { render, screen } from '@testing-library/react'
import { describe, it, expect, beforeEach, vi } from 'vitest'
import { ExportPanel } from './ExportPanel'
import { useAppStore, createDefaultPostprocess } from '../../state/store'
import type { CandidateAssets, DewarpResult, MatteResult, SegmentResult } from '../../core/types'

describe('ExportPanel', () => {
  const setupStore = (hasCandidate = true) => {
    const candidate: CandidateAssets = {
      meta: {
        id: 0,
        score: 0.9,
        bbox_xyxy_px: [100, 100, 400, 400],
        crop_box_xyxy_px: [90, 90, 410, 410],
        mask_area_px: 90000,
        files: { cutout_crop: 'crop.png', mask: 'mask.png' },
      },
      urls: { cutout_crop: 'blob:crop', mask: 'blob:mask' },
      blobs: { cutout_crop: new Blob(['crop']), mask: new Blob(['mask']) },
    }

    const result: SegmentResult = {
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
      zipBlob: new Blob(['zip-content']),
      dispose: vi.fn(),
    }

    useAppStore.setState({
      image: {
        file: new File(['img'], 'product.png', { type: 'image/png' }),
        url: 'blob:img',
        naturalWidth: 1000,
        naturalHeight: 800,
      },
      result,
      selectedCandidateId: hasCandidate ? 0 : null,
      postprocess: createDefaultPostprocess(hasCandidate ? 0 : null),
    })

    return { candidate, result }
  }

  beforeEach(() => {
    vi.restoreAllMocks()
  })

  it('renders general zip download when no candidate is selected', () => {
    setupStore(false)
    render(<ExportPanel />)

    expect(screen.getByText('Chưa chọn candidate')).toBeInTheDocument()
    expect(screen.getByRole('button', { name: /Tải toàn bộ kết quả \(ZIP\)/i })).toBeInTheDocument()
  })

  it('shows only Original in version selector when neither refined nor flattened exist', () => {
    setupStore(true)
    render(<ExportPanel />)

    expect(screen.getByText('Đang chọn #0')).toBeInTheDocument()
    expect(screen.getByText('Original')).toBeInTheDocument()
    expect(screen.queryByText('Refined')).toBeNull()
    expect(screen.queryByText('Flattened')).toBeNull()
  })

  it('lists Refined when postprocess.refined exists and downloads refined outputs', () => {
    setupStore(true)

    const mockRefined: MatteResult = {
      metadata: {
        operation: 'matte',
        image_size: [1000, 800],
        crop_box_xyxy_px: [90, 90, 410, 410],
        files: {},
        warnings: [],
        elapsed_ms: 20,
        model_id: 'vitmatte',
        dtype: 'float32',
        device: 'cpu',
        trimap_params: {},
        crop_padding_px: 32,
      },
      urls: { original_mask: 'm', refined_alpha: 'a', refined_cutout: 'c' },
      blobs: {
        original_mask: new Blob(),
        refined_alpha: new Blob(['refined-alpha']),
        refined_cutout: new Blob(['refined-cutout']),
      },
      zipBlob: new Blob(['matte-zip']),
      dispose: vi.fn(),
    }

    useAppStore.setState((s) => ({
      postprocess: { ...s.postprocess, refined: mockRefined, exportVersion: 'refined' },
    }))

    render(<ExportPanel />)

    expect(screen.getByText('Original')).toBeInTheDocument()
    expect(screen.getByText('Refined')).toBeInTheDocument()
    expect(screen.queryByText('Flattened')).toBeNull()

    expect(screen.getByRole('button', { name: /Full Refined Cutout/i })).toBeInTheDocument()
    expect(screen.getByRole('button', { name: /Tải Refined Crop PNG/i })).toBeInTheDocument()
    expect(screen.getByRole('button', { name: /Tải Refined Alpha/i })).toBeInTheDocument()
    expect(screen.getByRole('button', { name: /Tải Matte ZIP/i })).toBeInTheDocument()
  })

  it('lists Flattened when postprocess.flattened exists and downloads dewarp outputs', () => {
    setupStore(true)

    const mockFlattened: DewarpResult = {
      metadata: {
        operation: 'dewarp',
        mode: 'perspective',
        image_size: [1000, 800],
        crop_box_xyxy_px: null,
        output_size: [500, 500],
        files: {},
        warnings: [],
        elapsed_ms: 25,
        interpolation: 'linear',
        geometry: {},
      },
      geometry: {},
      urls: { warped_rgb: 'wrgb', warped_alpha: 'walpha', warped_cutout: 'wcut' },
      blobs: {
        warped_rgb: new Blob(['warped-rgb']),
        warped_alpha: new Blob(['warped-alpha']),
        warped_cutout: new Blob(['warped-cutout']),
      },
      zipBlob: new Blob(['dewarp-zip']),
      dispose: vi.fn(),
    }

    useAppStore.setState((s) => ({
      postprocess: { ...s.postprocess, flattened: mockFlattened, exportVersion: 'flattened' },
    }))

    render(<ExportPanel />)

    expect(screen.getByText('Original')).toBeInTheDocument()
    expect(screen.getByText('Flattened')).toBeInTheDocument()

    expect(screen.getByRole('button', { name: /Tải Warped Cutout PNG/i })).toBeInTheDocument()
    expect(screen.getByRole('button', { name: /Tải Warped RGB/i })).toBeInTheDocument()
    expect(screen.getByRole('button', { name: /Tải Warped Alpha/i })).toBeInTheDocument()
    expect(screen.getByRole('button', { name: /Tải Dewarp ZIP/i })).toBeInTheDocument()
  })
})
