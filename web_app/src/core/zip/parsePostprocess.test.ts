import { describe, expect, it, vi } from 'vitest'
import JSZip from 'jszip'
import { parseDewarpZip, parseMatteZip } from './parsePostprocess'
import type { DewarpMetadata, MatteMetadata } from '../types'

describe('parsePostprocess', () => {
  describe('parseMatteZip', () => {
    it('parses valid matte ZIP into MatteResult and disposes URLs', async () => {
      const zip = new JSZip()
      const mockMeta: MatteMetadata = {
        operation: 'matte',
        image_size: [800, 600],
        crop_box_xyxy_px: [100, 100, 400, 400],
        files: {
          original_mask: 'original_mask.png',
          refined_alpha: 'refined_alpha.png',
          refined_cutout: 'refined_cutout.png',
          trimap: 'trimap.png',
        },
        warnings: [],
        elapsed_ms: 120.5,
        model_id: 'vitmatte-small',
        dtype: 'float32',
        device: 'cpu',
        trimap_params: { erode_kernel_px: 3, dilate_kernel_px: 5 },
        crop_padding_px: 32,
      }

      zip.file('metadata.json', JSON.stringify(mockMeta))
      zip.file('original_mask.png', new Uint8Array([1, 2, 3]))
      zip.file('refined_alpha.png', new Uint8Array([4, 5, 6]))
      zip.file('refined_cutout.png', new Uint8Array([7, 8, 9]))
      zip.file('trimap.png', new Uint8Array([10, 11, 12]))

      const zipBlob = await zip.generateAsync({ type: 'blob' })

      const revokeSpy = vi.spyOn(URL, 'revokeObjectURL')
      const result = await parseMatteZip(zipBlob)

      expect(result.metadata.operation).toBe('matte')
      expect(result.metadata.crop_box_xyxy_px).toEqual([100, 100, 400, 400])
      expect(result.urls.original_mask).toMatch(/^blob:/)
      expect(result.urls.refined_alpha).toMatch(/^blob:/)
      expect(result.urls.refined_cutout).toMatch(/^blob:/)
      expect(result.urls.trimap).toMatch(/^blob:/)
      expect(result.blobs.original_mask.size).toBe(3)
      expect(result.blobs.refined_alpha.size).toBe(3)
      expect(result.blobs.refined_cutout.size).toBe(3)
      expect(result.blobs.trimap?.size).toBe(3)

      result.dispose()
      expect(revokeSpy).toHaveBeenCalledTimes(4)
    })

    it('throws error if metadata.json is missing in matte ZIP', async () => {
      const zip = new JSZip()
      zip.file('original_mask.png', new Uint8Array([1, 2]))
      const zipBlob = await zip.generateAsync({ type: 'blob' })

      await expect(parseMatteZip(zipBlob)).rejects.toThrow(/Missing metadata.json/)
    })
  })

  describe('parseDewarpZip', () => {
    it('parses valid dewarp ZIP into DewarpResult and disposes URLs', async () => {
      const zip = new JSZip()
      const mockMeta: DewarpMetadata = {
        operation: 'dewarp',
        mode: 'perspective',
        image_size: [1000, 800],
        crop_box_xyxy_px: null,
        output_size: [600, 400],
        files: {
          warped_rgb: 'warped_rgb.png',
          warped_alpha: 'warped_alpha.png',
          warped_cutout: 'warped_cutout.png',
          geometry: 'geometry.json',
        },
        warnings: [],
        elapsed_ms: 45.2,
        interpolation: 'linear',
        geometry: { homography: [[1, 0, 0], [0, 1, 0], [0, 0, 1]] },
      }

      zip.file('metadata.json', JSON.stringify(mockMeta))
      zip.file('geometry.json', JSON.stringify({ homography: [[1, 0, 0], [0, 1, 0], [0, 0, 1]] }))
      zip.file('warped_rgb.png', new Uint8Array([1, 2, 3]))
      zip.file('warped_alpha.png', new Uint8Array([4, 5, 6]))
      zip.file('warped_cutout.png', new Uint8Array([7, 8, 9]))

      const zipBlob = await zip.generateAsync({ type: 'blob' })

      const revokeSpy = vi.spyOn(URL, 'revokeObjectURL')
      const result = await parseDewarpZip(zipBlob)

      expect(result.metadata.operation).toBe('dewarp')
      expect(result.metadata.mode).toBe('perspective')
      expect(result.geometry).toHaveProperty('homography')
      expect(result.urls.warped_rgb).toMatch(/^blob:/)
      expect(result.urls.warped_alpha).toMatch(/^blob:/)
      expect(result.urls.warped_cutout).toMatch(/^blob:/)
      expect(result.blobs.warped_rgb.size).toBe(3)
      expect(result.blobs.warped_alpha.size).toBe(3)
      expect(result.blobs.warped_cutout.size).toBe(3)

      result.dispose()
      expect(revokeSpy).toHaveBeenCalledTimes(3)
      expect(result.auto_detection).toBeUndefined()
    })

    it('parses auto_detection from geometry.json or falls back to metadata.json', async () => {
      const mockAutoDetection = {
        method: 'approx_poly' as const,
        rectangularity: 0.965,
        warnings: ['test warning'],
        source_points: [[10, 10], [90, 10], [90, 80], [10, 80]] as [number, number][],
      }

      const mockMeta: DewarpMetadata = {
        operation: 'dewarp',
        mode: 'auto_perspective',
        image_size: [1000, 800],
        crop_box_xyxy_px: null,
        output_size: [600, 400],
        files: {
          warped_rgb: 'warped_rgb.png',
          warped_alpha: 'warped_alpha.png',
          warped_cutout: 'warped_cutout.png',
          geometry: 'geometry.json',
        },
        warnings: [],
        elapsed_ms: 50.0,
        interpolation: 'linear',
        geometry: {},
      }

      // Case 1: auto_detection in geometry.json
      const zip1 = new JSZip()
      zip1.file('metadata.json', JSON.stringify(mockMeta))
      zip1.file('geometry.json', JSON.stringify({ auto_detection: mockAutoDetection }))
      zip1.file('warped_rgb.png', new Uint8Array([1]))
      zip1.file('warped_alpha.png', new Uint8Array([2]))
      zip1.file('warped_cutout.png', new Uint8Array([3]))

      const zipBlob1 = await zip1.generateAsync({ type: 'blob' })
      const res1 = await parseDewarpZip(zipBlob1)
      expect(res1.auto_detection).toEqual(mockAutoDetection)
      expect(res1.autoDetection).toEqual(mockAutoDetection)
      res1.dispose()

      // Case 2: auto_detection in metadata.json fallback
      const zip2 = new JSZip()
      const metaWithAuto = { ...mockMeta, auto_detection: mockAutoDetection }
      zip2.file('metadata.json', JSON.stringify(metaWithAuto))
      zip2.file('warped_rgb.png', new Uint8Array([1]))
      zip2.file('warped_alpha.png', new Uint8Array([2]))
      zip2.file('warped_cutout.png', new Uint8Array([3]))

      const zipBlob2 = await zip2.generateAsync({ type: 'blob' })
      const res2 = await parseDewarpZip(zipBlob2)
      expect(res2.auto_detection).toEqual(mockAutoDetection)
      expect(res2.autoDetection).toEqual(mockAutoDetection)
      res2.dispose()
    })

    it('throws error if metadata.json is missing in dewarp ZIP', async () => {
      const zip = new JSZip()
      zip.file('warped_rgb.png', new Uint8Array([1, 2]))
      const zipBlob = await zip.generateAsync({ type: 'blob' })

      await expect(parseDewarpZip(zipBlob)).rejects.toThrow(/Missing metadata.json/)
    })
  })
})
