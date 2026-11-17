/**
 * Parse postprocess ZIP files (Matte & Dewarp) into typed results with Object URLs.
 */
import JSZip from 'jszip'
import { ApiError } from '../api/errors'
import type {
  DewarpResult,
  DewarpMetadata,
  MatteResult,
  MatteMetadata,
  AutoDetection,
} from '../types'

export async function parseMatteZip(zipBlob: Blob): Promise<MatteResult> {
  let zip: JSZip
  try {
    zip = await JSZip.loadAsync(zipBlob)
  } catch (err) {
    throw new ApiError(
      'server',
      null,
      `Failed to unpack matte ZIP archive: ${err instanceof Error ? err.message : String(err)}`,
    )
  }

  let metadataFile = zip.file('metadata.json') || zip.file('result/metadata.json')
  if (!metadataFile) {
    throw new ApiError('server', null, 'Missing metadata.json in matte ZIP')
  }

  let metadataText: string
  try {
    metadataText = await metadataFile.async('string')
  } catch (err) {
    throw new ApiError(
      'server',
      null,
      `Failed to read metadata.json: ${err instanceof Error ? err.message : String(err)}`,
    )
  }

  let metadata: MatteMetadata
  try {
    metadata = JSON.parse(metadataText)
  } catch (err) {
    throw new ApiError(
      'server',
      null,
      `Malformed JSON in metadata.json: ${err instanceof Error ? err.message : String(err)}`,
    )
  }

  if (
    !metadata ||
    typeof metadata !== 'object' ||
    metadata.operation !== 'matte' ||
    !Array.isArray(metadata.image_size) ||
    !Array.isArray(metadata.crop_box_xyxy_px)
  ) {
    throw new ApiError('server', null, 'Malformed metadata.json shape in matte ZIP')
  }

  const createdUrls: string[] = []
  const urls: MatteResult['urls'] = {
    original_mask: '',
    refined_alpha: '',
    refined_cutout: '',
  }
  const blobs: MatteResult['blobs'] = {
    original_mask: new Blob([]),
    refined_alpha: new Blob([]),
    refined_cutout: new Blob([]),
  }

  async function loadFile(name: string): Promise<Blob | null> {
    const entry = zip.file(name) || zip.file(`result/${name}`)
    if (!entry) return null
    const buffer = await entry.async('arraybuffer')
    return new Blob([buffer], { type: 'image/png' })
  }

  const origMaskBlob = await loadFile('original_mask.png')
  if (origMaskBlob) {
    blobs.original_mask = origMaskBlob
    const url = URL.createObjectURL(origMaskBlob)
    createdUrls.push(url)
    urls.original_mask = url
  }

  const refinedAlphaBlob = await loadFile('refined_alpha.png')
  if (refinedAlphaBlob) {
    blobs.refined_alpha = refinedAlphaBlob
    const url = URL.createObjectURL(refinedAlphaBlob)
    createdUrls.push(url)
    urls.refined_alpha = url
  }

  const refinedCutoutBlob = await loadFile('refined_cutout.png')
  if (refinedCutoutBlob) {
    blobs.refined_cutout = refinedCutoutBlob
    const url = URL.createObjectURL(refinedCutoutBlob)
    createdUrls.push(url)
    urls.refined_cutout = url
  }

  const trimapBlob = await loadFile('trimap.png')
  if (trimapBlob) {
    blobs.trimap = trimapBlob
    const url = URL.createObjectURL(trimapBlob)
    createdUrls.push(url)
    urls.trimap = url
  }

  return {
    metadata,
    urls,
    blobs,
    zipBlob,
    dispose: () => {
      for (const u of createdUrls) {
        URL.revokeObjectURL(u)
      }
      createdUrls.length = 0
    },
  }
}

export async function parseDewarpZip(zipBlob: Blob): Promise<DewarpResult> {
  let zip: JSZip
  try {
    zip = await JSZip.loadAsync(zipBlob)
  } catch (err) {
    throw new ApiError(
      'server',
      null,
      `Failed to unpack dewarp ZIP archive: ${err instanceof Error ? err.message : String(err)}`,
    )
  }

  let metadataFile = zip.file('metadata.json') || zip.file('result/metadata.json')
  if (!metadataFile) {
    throw new ApiError('server', null, 'Missing metadata.json in dewarp ZIP')
  }

  let metadataText: string
  try {
    metadataText = await metadataFile.async('string')
  } catch (err) {
    throw new ApiError(
      'server',
      null,
      `Failed to read metadata.json: ${err instanceof Error ? err.message : String(err)}`,
    )
  }

  let metadata: DewarpMetadata
  try {
    metadata = JSON.parse(metadataText)
  } catch (err) {
    throw new ApiError(
      'server',
      null,
      `Malformed JSON in metadata.json: ${err instanceof Error ? err.message : String(err)}`,
    )
  }

  if (
    !metadata ||
    typeof metadata !== 'object' ||
    metadata.operation !== 'dewarp' ||
    !Array.isArray(metadata.image_size) ||
    !Array.isArray(metadata.output_size)
  ) {
    throw new ApiError('server', null, 'Malformed metadata.json shape in dewarp ZIP')
  }

  let geometry: Record<string, unknown> = metadata.geometry || {}
  const geometryFile = zip.file('geometry.json') || zip.file('result/geometry.json')
  if (geometryFile) {
    try {
      const geoText = await geometryFile.async('string')
      geometry = JSON.parse(geoText)
    } catch {
      // Use geometry from metadata if geometry.json fails to parse
    }
  }

  let autoDetection: AutoDetection | undefined = undefined
  if (geometry && typeof geometry === 'object' && geometry.auto_detection) {
    autoDetection = geometry.auto_detection as AutoDetection
  } else if (metadata && typeof metadata === 'object' && metadata.auto_detection) {
    autoDetection = metadata.auto_detection as AutoDetection
  }

  const createdUrls: string[] = []
  const urls: DewarpResult['urls'] = {
    warped_rgb: '',
    warped_alpha: '',
    warped_cutout: '',
  }
  const blobs: DewarpResult['blobs'] = {
    warped_rgb: new Blob([]),
    warped_alpha: new Blob([]),
    warped_cutout: new Blob([]),
  }

  async function loadFile(name: string): Promise<Blob | null> {
    const entry = zip.file(name) || zip.file(`result/${name}`)
    if (!entry) return null
    const buffer = await entry.async('arraybuffer')
    return new Blob([buffer], { type: 'image/png' })
  }

  const warpedRgbBlob = await loadFile('warped_rgb.png')
  if (warpedRgbBlob) {
    blobs.warped_rgb = warpedRgbBlob
    const url = URL.createObjectURL(warpedRgbBlob)
    createdUrls.push(url)
    urls.warped_rgb = url
  }

  const warpedAlphaBlob = await loadFile('warped_alpha.png')
  if (warpedAlphaBlob) {
    blobs.warped_alpha = warpedAlphaBlob
    const url = URL.createObjectURL(warpedAlphaBlob)
    createdUrls.push(url)
    urls.warped_alpha = url
  }

  const warpedCutoutBlob = await loadFile('warped_cutout.png')
  if (warpedCutoutBlob) {
    blobs.warped_cutout = warpedCutoutBlob
    const url = URL.createObjectURL(warpedCutoutBlob)
    createdUrls.push(url)
    urls.warped_cutout = url
  }

  return {
    metadata,
    geometry,
    auto_detection: autoDetection,
    autoDetection,
    urls,
    blobs,
    zipBlob,
    dispose: () => {
      for (const u of createdUrls) {
        URL.revokeObjectURL(u)
      }
      createdUrls.length = 0
    },
  }
}
