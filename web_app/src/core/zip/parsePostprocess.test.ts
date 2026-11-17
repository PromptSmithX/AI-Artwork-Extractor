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
    })

    it('throws error if metadata.json is missing in dewarp ZIP', async () => {
      const zip = new JSZip()
      zip.file('warped_rgb.png', new Uint8Array([1, 2]))
      const zipBlob = await zip.generateAsync({ type: 'blob' })

      await expect(parseDewarpZip(zipBlob)).rejects.toThrow(/Missing metadata.json/)
    })
  })
})
