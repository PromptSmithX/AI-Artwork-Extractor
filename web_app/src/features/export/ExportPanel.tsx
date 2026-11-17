import React, { useState } from 'react'
import type { CandidateFileKey, ExportVersion } from '../../core/types'
import { useAppStore } from '../../state/store'
import { Button } from '../../components/Button'
import { SegmentedControl } from '../../components/SegmentedControl'
import { composeFullRefinedCutout } from '../../core/export/fullCutout'

export interface ExportPanelProps {
  className?: string
  style?: React.CSSProperties
}

export const ExportPanel: React.FC<ExportPanelProps> = ({ className = '', style }) => {
  const result = useAppStore((s) => s.result)
  const image = useAppStore((s) => s.image)
  const selectedCandidateId = useAppStore((s) => s.selectedCandidateId)
  const postprocess = useAppStore((s) => s.postprocess)
  const setExportVersion = useAppStore((s) => s.setExportVersion)

  const [isBuildingFull, setIsBuildingFull] = useState(false)
  const [isBuildingRefinedFull, setIsBuildingRefinedFull] = useState(false)

  if (!result) return null

  const selectedCandidate = result.candidates.find((c) => c.meta.id === selectedCandidateId)
  const baseName = image ? image.file.name.replace(/\.[^/.]+$/, '') : 'artwork'
  const padId = selectedCandidate ? String(selectedCandidate.meta.id).padStart(2, '0') : '00'

  const downloadFile = (blobOrUrl: Blob | string | undefined, filename: string) => {
    if (!blobOrUrl) return
    const url = typeof blobOrUrl === 'string' ? blobOrUrl : URL.createObjectURL(blobOrUrl)
    const link = document.createElement('a')
    link.href = url
    link.download = filename
    document.body.appendChild(link)
    link.click()
    document.body.removeChild(link)
    if (typeof blobOrUrl !== 'string') {
      URL.revokeObjectURL(url)
    }
  }

  const handleDownloadCandidateAsset = (key: CandidateFileKey) => {
    if (!selectedCandidate) return
    const blob = selectedCandidate.blobs[key]
    const url = selectedCandidate.urls[key]
    const filename = `${baseName}_cand${padId}_${key}.png`
    downloadFile(blob || url, filename)
  }

  const handleDownloadFullCutout = async () => {
    if (!selectedCandidate) return
    setIsBuildingFull(true)
    try {
      const getFullCutoutBlob = useAppStore.getState().getFullCutoutBlob
      const blob = await getFullCutoutBlob(selectedCandidate.meta.id)
      if (blob) {
        downloadFile(blob, `${baseName}_cand${padId}_cutout_full.png`)
      }
    } finally {
      setIsBuildingFull(false)
    }
  }

  const handleDownloadRefinedFull = async () => {
    if (!postprocess.refined || !result) return
    setIsBuildingRefinedFull(true)
    try {
      const fullBlob = await composeFullRefinedCutout(
        postprocess.refined.blobs.refined_cutout,
        postprocess.refined.metadata.crop_box_xyxy_px,
        result.metadata.image_size,
      )
      downloadFile(fullBlob, `${baseName}_cand${padId}_refined_cutout_full.png`)
    } finally {
      setIsBuildingRefinedFull(false)
    }
  }

  const handleDownloadZip = () => {
    if (!result.zipBlob) return
    downloadFile(result.zipBlob, `${baseName}_result.zip`)
  }

  const canBuildFull =
    selectedCandidate !== undefined &&
    Boolean(
      selectedCandidate.blobs.cutout ||
        (selectedCandidate.blobs.cutout_crop && selectedCandidate.meta.crop_box_xyxy_px),
    )

  // Version options: only list existing versions
  const versionOptions = [
    { value: 'original' as ExportVersion, label: 'Original' },
    ...(postprocess.refined ? [{ value: 'refined' as ExportVersion, label: 'Refined' }] : []),
    ...(postprocess.flattened ? [{ value: 'flattened' as ExportVersion, label: 'Flattened' }] : []),
  ]

  const activeVersion: ExportVersion =
    postprocess.exportVersion === 'refined' && !postprocess.refined
      ? 'original'
      : postprocess.exportVersion === 'flattened' && !postprocess.flattened
      ? 'original'
      : postprocess.exportVersion

  return (
    <div
      data-testid="export-panel"
      className={`app-export-panel ${className}`}
      style={{
        display: 'flex',
        flexDirection: 'column',
        gap: '10px',
        padding: '12px',
        background: 'var(--bg-canvas)',
        border: '1px solid var(--border-subtle)',
        borderRadius: 'var(--radius-md)',
        fontSize: '12px',
        ...style,
      }}
    >
      <div style={{ display: 'flex', alignItems: 'center', justifyContent: 'space-between' }}>
        <span style={{ fontSize: '11px', fontWeight: 600, color: 'var(--text-secondary)' }}>
          XUẤT FILE (EXPORT)
        </span>
        {selectedCandidate ? (
          <span style={{ fontSize: '11px', color: 'var(--accent-primary)', fontWeight: 500 }}>
            Đang chọn #{selectedCandidate.meta.id}
          </span>
        ) : (
          <span style={{ fontSize: '11px', color: 'var(--text-muted)' }}>
            Chưa chọn candidate
          </span>
        )}
      </div>

      {selectedCandidate && (
        <div style={{ display: 'flex', flexDirection: 'column', gap: '6px' }}>
          <div style={{ display: 'flex', alignItems: 'center', justifyContent: 'space-between' }}>
            <span style={{ fontSize: '11px', color: 'var(--text-secondary)' }}>Phiên bản xuất:</span>
          </div>
          <SegmentedControl<ExportVersion>
            size="sm"
            fullWidth
            value={activeVersion}
            onChange={setExportVersion}
            options={versionOptions}
          />
        </div>
      )}

      {selectedCandidate ? (
        <>
          {activeVersion === 'original' && (
            <div style={{ display: 'grid', gridTemplateColumns: '1fr 1fr', gap: '6px' }}>
              <Button
                variant="primary"
                size="sm"
                onClick={() =>
                  handleDownloadCandidateAsset(
                    selectedCandidate.urls.cutout_crop ? 'cutout_crop' : 'cutout',
                  )
                }
              >
                Tải Cutout Crop PNG
              </Button>
              <Button
                variant="secondary"
                size="sm"
                loading={isBuildingFull}
                disabled={!canBuildFull}
                title={canBuildFull ? 'Tải ảnh cutout đầy đủ kích thước gốc' : 'Không có dữ liệu crop box để tái tạo full cutout'}
                onClick={handleDownloadFullCutout}
              >
                Full-canvas cutout PNG
              </Button>
              <Button
                variant="secondary"
                size="sm"
                onClick={() => handleDownloadCandidateAsset('mask')}
              >
                Tải Mask PNG
              </Button>
              <Button
                variant="secondary"
                size="sm"
                onClick={handleDownloadZip}
              >
                Tải File ZIP
              </Button>
            </div>
          )}

          {activeVersion === 'refined' && postprocess.refined && (
            <div style={{ display: 'grid', gridTemplateColumns: '1fr 1fr', gap: '6px' }}>
              <Button
                variant="primary"
                size="sm"
                loading={isBuildingRefinedFull}
                onClick={handleDownloadRefinedFull}
              >
                Full Refined Cutout
              </Button>
              <Button
                variant="secondary"
                size="sm"
                onClick={() =>
                  downloadFile(
                    postprocess.refined?.blobs.refined_cutout,
                    `${baseName}_cand${padId}_refined_cutout_crop.png`,
                  )
                }
              >
                Tải Refined Crop PNG
              </Button>
              <Button
                variant="secondary"
                size="sm"
                onClick={() =>
                  downloadFile(
                    postprocess.refined?.blobs.refined_alpha,
                    `${baseName}_cand${padId}_refined_alpha.png`,
                  )
                }
              >
                Tải Refined Alpha
              </Button>
              <Button
                variant="secondary"
                size="sm"
                onClick={() =>
                  downloadFile(
                    postprocess.refined?.zipBlob,
                    `${baseName}_cand${padId}_matte.zip`,
                  )
                }
              >
                Tải Matte ZIP
              </Button>
            </div>
          )}

          {activeVersion === 'flattened' && postprocess.flattened && (
            <div style={{ display: 'grid', gridTemplateColumns: '1fr 1fr', gap: '6px' }}>
              <Button
                variant="primary"
                size="sm"
                onClick={() =>
                  downloadFile(
                    postprocess.flattened?.blobs.warped_cutout,
                    `${baseName}_cand${padId}_warped_cutout.png`,
                  )
                }
              >
                Tải Warped Cutout PNG
              </Button>
              <Button
                variant="secondary"
                size="sm"
                onClick={() =>
                  downloadFile(
                    postprocess.flattened?.blobs.warped_rgb,
                    `${baseName}_cand${padId}_warped_rgb.png`,
                  )
                }
              >
                Tải Warped RGB
              </Button>
              <Button
                variant="secondary"
                size="sm"
                onClick={() =>
                  downloadFile(
                    postprocess.flattened?.blobs.warped_alpha,
                    `${baseName}_cand${padId}_warped_alpha.png`,
                  )
                }
              >
                Tải Warped Alpha
              </Button>
              <Button
                variant="secondary"
                size="sm"
                onClick={() =>
                  downloadFile(
                    postprocess.flattened?.zipBlob,
                    `${baseName}_cand${padId}_dewarp.zip`,
                  )
                }
              >
                Tải Dewarp ZIP
              </Button>
            </div>
          )}
        </>
      ) : (
        <div style={{ display: 'flex', flexDirection: 'column', gap: '8px' }}>
          <div style={{ fontSize: '11px', color: 'var(--text-secondary)' }}>
            Chọn 1 candidate ở thanh dưới để tải ảnh PNG trong suốt hoặc tải toàn bộ kết quả ZIP.
          </div>
          <Button variant="secondary" size="sm" onClick={handleDownloadZip}>
            Tải toàn bộ kết quả (ZIP)
          </Button>
        </div>
      )}
    </div>
  )
}
