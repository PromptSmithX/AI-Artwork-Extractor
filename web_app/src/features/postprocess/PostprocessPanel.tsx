import React, { useState, useEffect } from 'react'
import { useAppStore } from '../../state/store'
import { useToast } from '../../components/useToast'
import { Button } from '../../components/Button'
import { SegmentedControl } from '../../components/SegmentedControl'
import { Slider } from '../../components/Slider'
import { Tabs } from '../../components/Tabs'
import { BackgroundToggle, type PreviewBackground } from '../preview/BackgroundToggle'
import { CompareSlider } from '../preview/CompareSlider'
import type { FlattenMode } from '../../core/types'

export interface PostprocessPanelProps {
  className?: string
  style?: React.CSSProperties
}

type RefinePreviewTab = 'sam_mask' | 'trimap' | 'refined_alpha' | 'compare'
type FlattenPreviewTab = 'cutout' | 'rgb' | 'alpha'

export const PostprocessPanel: React.FC<PostprocessPanelProps> = ({
  className = '',
  style,
}) => {
  const health = useAppStore((s) => s.health)
  const result = useAppStore((s) => s.result)
  const selectedCandidateId = useAppStore((s) => s.selectedCandidateId)
  const postprocess = useAppStore((s) => s.postprocess)

  const setRefineEnabled = useAppStore((s) => s.setRefineEnabled)
  const setFlattenEnabled = useAppStore((s) => s.setFlattenEnabled)
  const setRefineParams = useAppStore((s) => s.setRefineParams)
  const resetRefineParams = useAppStore((s) => s.resetRefineParams)
  const previewRefine = useAppStore((s) => s.previewRefine)
  const applyRefine = useAppStore((s) => s.applyRefine)
  const discardRefine = useAppStore((s) => s.discardRefine)

  const setFlattenMode = useAppStore((s) => s.setFlattenMode)
  const undoFlattenPoint = useAppStore((s) => s.undoFlattenPoint)
  const resetFlattenPoints = useAppStore((s) => s.resetFlattenPoints)
  const seedTpsGrid = useAppStore((s) => s.seedTpsGrid)
  const setFlattenOutputSize = useAppStore((s) => s.setFlattenOutputSize)
  const previewFlatten = useAppStore((s) => s.previewFlatten)
  const applyFlatten = useAppStore((s) => s.applyFlatten)
  const discardFlatten = useAppStore((s) => s.discardFlatten)

  const { showApiErrorToast } = useToast()

  const [refineTab, setRefineTab] = useState<RefinePreviewTab>('compare')
  const [flattenTab, setFlattenTab] = useState<FlattenPreviewTab>('cutout')
  const [bgMode, setBgMode] = useState<PreviewBackground>('checker')
  const [isApplyingRefine, setIsApplyingRefine] = useState(false)

  const isRefining = postprocess.refineStatus === 'loading'
  const isFlattening = postprocess.flattenStatus === 'loading'
  const [refineElapsedMs, setRefineElapsedMs] = useState(0)
  const [flattenElapsedMs, setFlattenElapsedMs] = useState(0)

  useEffect(() => {
    if (!isRefining) return
    const start = postprocess.refineStartedAt || Date.now()
    const timer = setInterval(() => {
      setRefineElapsedMs(Date.now() - start)
    }, 100)
    return () => {
      clearInterval(timer)
      setRefineElapsedMs(0)
    }
  }, [isRefining, postprocess.refineStartedAt])

  useEffect(() => {
    if (!isFlattening) return
    const start = postprocess.flattenStartedAt || Date.now()
    const timer = setInterval(() => {
      setFlattenElapsedMs(Date.now() - start)
    }, 100)
    return () => {
      clearInterval(timer)
      setFlattenElapsedMs(0)
    }
  }, [isFlattening, postprocess.flattenStartedAt])

  // Watch for errors and show toast
  useEffect(() => {
    if (postprocess.refineError) {
      showApiErrorToast(postprocess.refineError.kind, postprocess.refineError.detail)
    }
  }, [postprocess.refineError, showApiErrorToast])

  useEffect(() => {
    if (postprocess.flattenError) {
      showApiErrorToast(postprocess.flattenError.kind, postprocess.flattenError.detail)
    }
  }, [postprocess.flattenError, showApiErrorToast])

  if (!result || selectedCandidateId === null) {
    return null
  }

  const selectedCandidate = result.candidates.find((c) => c.meta.id === selectedCandidateId)
  const isMattingDisabled = health !== null && health.matting_enabled === false

  const handleApplyRefine = async () => {
    setIsApplyingRefine(true)
    try {
      await applyRefine()
    } finally {
      setIsApplyingRefine(false)
    }
  }

  const getBgStyle = (mode: PreviewBackground): React.CSSProperties => {
    if (mode === 'dark') return { background: '#000000' }
    if (mode === 'light') return { background: '#ffffff' }
    return {
      background: 'repeating-conic-gradient(#202020 0% 25%, #2a2a2a 0% 50%) 50% / 16px 16px',
    }
  }

  return (
    <div
      data-testid="postprocess-panel"
      className={`app-postprocess-panel ${className}`}
      style={{
        display: 'flex',
        flexDirection: 'column',
        gap: '12px',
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
          HẬU XỬ LÝ (POST-PROCESS)
        </span>
        <span style={{ fontSize: '11px', color: 'var(--accent-primary)', fontWeight: 500 }}>
          #{selectedCandidateId}
        </span>
      </div>

      {/* SECTION 1: REFINE EDGES (ViTMatte-S) */}
      <div
        style={{
          display: 'flex',
          flexDirection: 'column',
          gap: '8px',
          padding: '8px',
          background: 'var(--bg-panel)',
          borderRadius: 'var(--radius-sm)',
          border: '1px solid var(--border-subtle)',
        }}
      >
        <div style={{ display: 'flex', alignItems: 'center', justifyContent: 'space-between' }}>
          <label style={{ display: 'flex', alignItems: 'center', gap: '6px', cursor: isMattingDisabled ? 'not-allowed' : 'pointer' }}>
            <input
              type="checkbox"
              checked={postprocess.refineEnabled}
              disabled={isMattingDisabled}
              onChange={(e) => setRefineEnabled(e.target.checked)}
              style={{ cursor: isMattingDisabled ? 'not-allowed' : 'pointer' }}
            />
            <span style={{ fontWeight: 600, color: isMattingDisabled ? 'var(--text-muted)' : 'var(--text-primary)' }}>
              Refine edges
            </span>
          </label>
          <span
            style={{
              fontSize: '10px',
              padding: '1px 6px',
              borderRadius: 'var(--radius-sm)',
              background: 'rgba(99, 102, 241, 0.15)',
              color: 'var(--accent-primary)',
              fontWeight: 600,
            }}
          >
            ViTMatte-S
          </span>
        </div>

        {isMattingDisabled && (
          <div style={{ fontSize: '11px', color: 'var(--text-muted)', fontStyle: 'italic' }}>
            Edge refinement (ViTMatte) is disabled on this server.
          </div>
        )}

        {postprocess.refineEnabled && !isMattingDisabled && (
          <div style={{ display: 'flex', flexDirection: 'column', gap: '8px', marginTop: '4px' }}>
            {/* Kernel controls (Odd numbers only) */}
            <Slider
              label="Erode kernel"
              value={postprocess.refineParams.erodeKernelPx}
              min={1}
              max={51}
              step={2}
              formatValue={(v) => `${Math.round(v)} px`}
              onChange={(v) => {
                let odd = Math.round(v)
                if (odd % 2 === 0) odd += 1
                setRefineParams({ erodeKernelPx: odd })
              }}
            />

            <Slider
              label="Dilate kernel"
              value={postprocess.refineParams.dilateKernelPx}
              min={1}
              max={51}
              step={2}
              formatValue={(v) => `${Math.round(v)} px`}
              onChange={(v) => {
                let odd = Math.round(v)
                if (odd % 2 === 0) odd += 1
                setRefineParams({ dilateKernelPx: odd })
              }}
            />

            <div style={{ display: 'grid', gridTemplateColumns: '1fr 1fr', gap: '6px' }}>
              <div>
                <label style={{ fontSize: '10px', color: 'var(--text-secondary)' }}>Erode Iter</label>
                <input
                  type="number"
                  min="0"
                  max="10"
                  value={postprocess.refineParams.erodeIterations}
                  onChange={(e) => setRefineParams({ erodeIterations: parseInt(e.target.value) || 0 })}
                  style={{
                    width: '100%',
                    padding: '3px 6px',
                    borderRadius: 'var(--radius-sm)',
                    border: '1px solid var(--border-default)',
                    background: 'var(--bg-canvas)',
                    color: 'var(--text-primary)',
                    fontSize: '11px',
                  }}
                />
              </div>
              <div>
                <label style={{ fontSize: '10px', color: 'var(--text-secondary)' }}>Dilate Iter</label>
                <input
                  type="number"
                  min="0"
                  max="10"
                  value={postprocess.refineParams.dilateIterations}
                  onChange={(e) => setRefineParams({ dilateIterations: parseInt(e.target.value) || 0 })}
                  style={{
                    width: '100%',
                    padding: '3px 6px',
                    borderRadius: 'var(--radius-sm)',
                    border: '1px solid var(--border-default)',
                    background: 'var(--bg-canvas)',
                    color: 'var(--text-primary)',
                    fontSize: '11px',
                  }}
                />
              </div>
            </div>

            <div style={{ display: 'flex', gap: '6px', justifyContent: 'flex-end' }}>
              <Button size="sm" variant="ghost" onClick={resetRefineParams}>
                Reset defaults
              </Button>
              <Button
                size="sm"
                variant="primary"
                loading={postprocess.refineStatus === 'loading'}
                onClick={previewRefine}
              >
                {postprocess.refineStatus === 'loading'
                  ? `Đang refine... (${(refineElapsedMs / 1000).toFixed(1)}s)`
                  : 'Preview refinement'}
              </Button>
            </div>

            {/* Refine preview section */}
            {postprocess.refinePreview && (
              <div
                style={{
                  display: 'flex',
                  flexDirection: 'column',
                  gap: '8px',
                  padding: '8px',
                  background: 'var(--bg-canvas)',
                  borderRadius: 'var(--radius-sm)',
                  border: '1px solid var(--border-default)',
                }}
              >
                <div
                  style={{
                    display: 'flex',
                    alignItems: 'center',
                    justifyContent: 'space-between',
                    flexWrap: 'wrap',
                    gap: '4px',
                  }}
                >
                  <div style={{ overflowX: 'auto', maxWidth: '100%', WebkitOverflowScrolling: 'touch' }}>
                    <Tabs<RefinePreviewTab>
                      size="sm"
                      activeTab={refineTab}
                      onChange={setRefineTab}
                      tabs={[
                        { id: 'sam_mask', label: 'Mask' },
                        ...(postprocess.refinePreview.urls.trimap ? [{ id: 'trimap' as RefinePreviewTab, label: 'Trimap' }] : []),
                        { id: 'refined_alpha', label: 'Alpha' },
                        { id: 'compare', label: 'Compare' },
                      ]}
                    />
                  </div>
                  <BackgroundToggle value={bgMode} onChange={setBgMode} />
                </div>

                {/* Tab preview content */}
                <div
                  style={{
                    height: '160px',
                    position: 'relative',
                    overflow: 'hidden',
                    borderRadius: 'var(--radius-sm)',
                    border: '1px solid var(--border-subtle)',
                    display: 'flex',
                    alignItems: 'center',
                    justifyContent: 'center',
                    ...getBgStyle(bgMode),
                  }}
                >
                  {refineTab === 'compare' && (
                    <CompareSlider
                      originalUrl={selectedCandidate?.urls.cutout_crop || selectedCandidate?.urls.cutout || ''}
                      cutoutUrl={postprocess.refinePreview.urls.refined_cutout}
                      backgroundStyle={getBgStyle(bgMode)}
                    />
                  )}
                  {refineTab === 'sam_mask' && (
                    <img
                      src={postprocess.refinePreview.urls.original_mask}
                      alt="Original SAM Mask"
                      style={{ maxHeight: '100%', maxWidth: '100%', objectFit: 'contain' }}
                    />
                  )}
                  {refineTab === 'trimap' && postprocess.refinePreview.urls.trimap && (
                    <img
                      src={postprocess.refinePreview.urls.trimap}
                      alt="Trimap"
                      style={{ maxHeight: '100%', maxWidth: '100%', objectFit: 'contain' }}
                    />
                  )}
                  {refineTab === 'refined_alpha' && (
                    <img
                      src={postprocess.refinePreview.urls.refined_alpha}
                      alt="Refined Alpha"
                      style={{ maxHeight: '100%', maxWidth: '100%', objectFit: 'contain' }}
                    />
                  )}
                </div>

                <div style={{ display: 'flex', gap: '6px', justifyContent: 'flex-end' }}>
                  <Button size="sm" variant="secondary" onClick={discardRefine}>
                    Discard
                  </Button>
                  <Button
                    size="sm"
                    variant="primary"
                    loading={isApplyingRefine}
                    onClick={handleApplyRefine}
                  >
                    Apply
                  </Button>
                </div>
              </div>
            )}

            {postprocess.refined && !postprocess.refinePreview && (
              <div
                style={{
                  fontSize: '11px',
                  color: 'var(--accent-primary)',
                  fontWeight: 600,
                  display: 'flex',
                  alignItems: 'center',
                  gap: '4px',
                }}
              >
                <span>✓ Đã áp dụng ViTMatte</span>
              </div>
            )}
          </div>
        )}
      </div>

      {/* SECTION 2: FLATTEN ARTWORK (Dewarp) */}
      <div
        style={{
          display: 'flex',
          flexDirection: 'column',
          gap: '8px',
          padding: '8px',
          background: 'var(--bg-panel)',
          borderRadius: 'var(--radius-sm)',
          border: '1px solid var(--border-subtle)',
        }}
      >
        <div style={{ display: 'flex', alignItems: 'center', justifyContent: 'space-between' }}>
          <label style={{ display: 'flex', alignItems: 'center', gap: '6px', cursor: 'pointer' }}>
            <input
              type="checkbox"
              checked={postprocess.flattenEnabled}
              onChange={(e) => setFlattenEnabled(e.target.checked)}
              style={{ cursor: 'pointer' }}
            />
            <span style={{ fontWeight: 600, color: 'var(--text-primary)' }}>
              Flatten artwork
            </span>
          </label>
        </div>

        {postprocess.flattenEnabled && (
          <div style={{ display: 'flex', flexDirection: 'column', gap: '8px', marginTop: '4px' }}>
            <SegmentedControl<FlattenMode>
              size="sm"
              fullWidth
              value={postprocess.flattenMode}
              onChange={setFlattenMode}
              options={[
                { value: 'perspective', label: 'Perspective' },
                { value: 'tps', label: 'Mesh (TPS)' },
              ]}
            />

            {postprocess.flattenMode === 'perspective' ? (
              <div style={{ display: 'flex', flexDirection: 'column', gap: '6px' }}>
                <p style={{ fontSize: '11px', color: 'var(--text-secondary)', margin: 0 }}>
                  Click 4 góc trên canvas theo thứ tự: TL (Trên-Trái) → TR (Trên-Phải) → BR (Dưới-Phải) → BL (Dưới-Trái).
                </p>
                <div style={{ fontSize: '11px', color: 'var(--accent-primary)', fontWeight: 500 }}>
                  Đã đặt: {postprocess.points.source.length} / 4 góc
                </div>
                <div style={{ display: 'grid', gridTemplateColumns: '1fr 1fr', gap: '6px' }}>
                  <div>
                    <label style={{ fontSize: '10px', color: 'var(--text-secondary)' }}>Width (px)</label>
                    <input
                      type="number"
                      placeholder="Auto"
                      value={postprocess.outputSize?.[0] ?? ''}
                      onChange={(e) => {
                        const val = parseInt(e.target.value)
                        setFlattenOutputSize(val > 0 ? [val, postprocess.outputSize?.[1] || val] : null)
                      }}
                      style={{
                        width: '100%',
                        padding: '3px 6px',
                        borderRadius: 'var(--radius-sm)',
                        border: '1px solid var(--border-default)',
                        background: 'var(--bg-canvas)',
                        color: 'var(--text-primary)',
                        fontSize: '11px',
                      }}
                    />
                  </div>
                  <div>
                    <label style={{ fontSize: '10px', color: 'var(--text-secondary)' }}>Height (px)</label>
                    <input
                      type="number"
                      placeholder="Auto"
                      value={postprocess.outputSize?.[1] ?? ''}
                      onChange={(e) => {
                        const val = parseInt(e.target.value)
                        setFlattenOutputSize(val > 0 ? [postprocess.outputSize?.[0] || val, val] : null)
                      }}
                      style={{
                        width: '100%',
                        padding: '3px 6px',
                        borderRadius: 'var(--radius-sm)',
                        border: '1px solid var(--border-default)',
                        background: 'var(--bg-canvas)',
                        color: 'var(--text-primary)',
                        fontSize: '11px',
                      }}
                    />
                  </div>
                </div>
              </div>
            ) : (
              <div style={{ display: 'flex', flexDirection: 'column', gap: '6px' }}>
                <p style={{ fontSize: '11px', color: 'var(--text-secondary)', margin: 0 }}>
                  Đặt các điểm điều khiển (N ≥ 4) trên vùng cong và khung phẳng tương ứng.
                </p>
                <div style={{ display: 'flex', alignItems: 'center', justifyContent: 'space-between' }}>
                  <span style={{ fontSize: '11px', color: 'var(--accent-primary)', fontWeight: 500 }}>
                    Đã đặt: {postprocess.points.source.length} điểm
                  </span>
                  <Button size="sm" variant="secondary" onClick={() => seedTpsGrid(3, 3)}>
                    Lưới (3×3 Grid)
                  </Button>
                </div>
                <div style={{ display: 'grid', gridTemplateColumns: '1fr 1fr', gap: '6px' }}>
                  <div>
                    <label style={{ fontSize: '10px', color: 'var(--text-secondary)' }}>Output Width *</label>
                    <input
                      type="number"
                      value={postprocess.outputSize?.[0] ?? ''}
                      onChange={(e) => {
                        const val = parseInt(e.target.value) || 0
                        setFlattenOutputSize([val, postprocess.outputSize?.[1] || val])
                      }}
                      style={{
                        width: '100%',
                        padding: '3px 6px',
                        borderRadius: 'var(--radius-sm)',
                        border: '1px solid var(--border-default)',
                        background: 'var(--bg-canvas)',
                        color: 'var(--text-primary)',
                        fontSize: '11px',
                      }}
                    />
                  </div>
                  <div>
                    <label style={{ fontSize: '10px', color: 'var(--text-secondary)' }}>Output Height *</label>
                    <input
                      type="number"
                      value={postprocess.outputSize?.[1] ?? ''}
                      onChange={(e) => {
                        const val = parseInt(e.target.value) || 0
                        setFlattenOutputSize([postprocess.outputSize?.[0] || val, val])
                      }}
                      style={{
                        width: '100%',
                        padding: '3px 6px',
                        borderRadius: 'var(--radius-sm)',
                        border: '1px solid var(--border-default)',
                        background: 'var(--bg-canvas)',
                        color: 'var(--text-primary)',
                        fontSize: '11px',
                      }}
                    />
                  </div>
                </div>
              </div>
            )}

            {/* Point operation buttons: Undo, Reset */}
            <div style={{ display: 'flex', gap: '6px', justifyContent: 'flex-end' }}>
              <Button
                size="sm"
                variant="ghost"
                disabled={postprocess.points.source.length === 0}
                onClick={undoFlattenPoint}
              >
                Undo
              </Button>
              <Button
                size="sm"
                variant="ghost"
                disabled={postprocess.points.source.length === 0}
                onClick={resetFlattenPoints}
              >
                Reset
              </Button>
              <Button
                size="sm"
                variant="primary"
                loading={postprocess.flattenStatus === 'loading'}
                onClick={previewFlatten}
              >
                {postprocess.flattenStatus === 'loading'
                  ? `Đang flatten... (${(flattenElapsedMs / 1000).toFixed(1)}s)`
                  : 'Preview flatten'}
              </Button>
            </div>

            {/* Flatten preview section */}
            {postprocess.flattenPreview && (
              <div
                style={{
                  display: 'flex',
                  flexDirection: 'column',
                  gap: '8px',
                  padding: '8px',
                  background: 'var(--bg-canvas)',
                  borderRadius: 'var(--radius-sm)',
                  border: '1px solid var(--border-default)',
                }}
              >
                <div
                  style={{
                    display: 'flex',
                    alignItems: 'center',
                    justifyContent: 'space-between',
                    flexWrap: 'wrap',
                    gap: '4px',
                  }}
                >
                  <div style={{ overflowX: 'auto', maxWidth: '100%', WebkitOverflowScrolling: 'touch' }}>
                    <Tabs<FlattenPreviewTab>
                      size="sm"
                      activeTab={flattenTab}
                      onChange={setFlattenTab}
                      tabs={[
                        { id: 'cutout', label: 'Cutout' },
                        { id: 'rgb', label: 'RGB' },
                        { id: 'alpha', label: 'Alpha' },
                      ]}
                    />
                  </div>
                  <BackgroundToggle value={bgMode} onChange={setBgMode} />
                </div>

                <div
                  style={{
                    height: '160px',
                    position: 'relative',
                    overflow: 'hidden',
                    borderRadius: 'var(--radius-sm)',
                    border: '1px solid var(--border-subtle)',
                    display: 'flex',
                    alignItems: 'center',
                    justifyContent: 'center',
                    ...getBgStyle(bgMode),
                  }}
                >
                  {flattenTab === 'cutout' && (
                    <img
                      src={postprocess.flattenPreview.urls.warped_cutout}
                      alt="Warped Cutout"
                      style={{ maxHeight: '100%', maxWidth: '100%', objectFit: 'contain' }}
                    />
                  )}
                  {flattenTab === 'rgb' && (
                    <img
                      src={postprocess.flattenPreview.urls.warped_rgb}
                      alt="Warped RGB"
                      style={{ maxHeight: '100%', maxWidth: '100%', objectFit: 'contain' }}
                    />
                  )}
                  {flattenTab === 'alpha' && (
                    <img
                      src={postprocess.flattenPreview.urls.warped_alpha}
                      alt="Warped Alpha"
                      style={{ maxHeight: '100%', maxWidth: '100%', objectFit: 'contain' }}
                    />
                  )}
                </div>

                <div style={{ display: 'flex', gap: '6px', justifyContent: 'flex-end' }}>
                  <Button size="sm" variant="secondary" onClick={discardFlatten}>
                    Cancel
                  </Button>
                  <Button size="sm" variant="primary" onClick={applyFlatten}>
                    Apply
                  </Button>
                </div>
              </div>
            )}

            {postprocess.flattened && !postprocess.flattenPreview && (
              <div
                style={{
                  fontSize: '11px',
                  color: 'var(--accent-primary)',
                  fontWeight: 600,
                  display: 'flex',
                  alignItems: 'center',
                  gap: '4px',
                }}
              >
                <span>✓ Đã áp dụng Flatten</span>
              </div>
            )}
          </div>
        )}
      </div>
    </div>
  )
}
