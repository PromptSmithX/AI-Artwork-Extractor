import React, { useRef, useState, useCallback, useMemo } from 'react'
import type { FlattenMode } from '../../core/types'
import { orderQuadClockwise } from './quadOrder'

export interface SvgFlattenOverlayProps {
  displayWidth: number
  displayHeight: number
  naturalWidth: number
  naturalHeight: number
  scale: number
  mode: FlattenMode
  sourcePoints: [number, number][]
  targetPoints: [number, number][]
  onSourcePointsChange: (points: [number, number][]) => void
  onTargetPointsChange?: (points: [number, number][]) => void
  onAddPoint: (sourcePoint: [number, number], targetPoint?: [number, number]) => void
  onDragEnd?: () => void
}

type DragTarget =
  | { type: 'source'; index: number }
  | { type: 'target'; index: number }

const PERSPECTIVE_LABELS = ['TL', 'TR', 'BR', 'BL']

export const SvgFlattenOverlay: React.FC<SvgFlattenOverlayProps> = ({
  displayWidth,
  displayHeight,
  naturalWidth,
  naturalHeight,
  scale,
  mode,
  sourcePoints,
  targetPoints,
  onSourcePointsChange,
  onTargetPointsChange,
  onAddPoint,
  onDragEnd,
}) => {
  const svgRef = useRef<SVGSVGElement>(null)
  const [activeDrag, setActiveDrag] = useState<DragTarget | null>(null)

  const getSvgPoint = useCallback(
    (e: React.PointerEvent | PointerEvent) => {
      if (!svgRef.current) {
        return { displayX: 0, displayY: 0, naturalX: 0, naturalY: 0 }
      }
      const rect = svgRef.current.getBoundingClientRect()
      const displayX = e.clientX - rect.left
      const displayY = e.clientY - rect.top
      const naturalX = Math.max(0, Math.min(naturalWidth, Math.round(displayX / scale)))
      const naturalY = Math.max(0, Math.min(naturalHeight, Math.round(displayY / scale)))
      return { displayX, displayY, naturalX, naturalY }
    },
    [naturalWidth, naturalHeight, scale],
  )

  const handleSvgPointerDown = (e: React.PointerEvent) => {
    if (e.button !== 0) return
    const pt = getSvgPoint(e)

    if (mode === 'perspective' || mode === 'auto') {
      if (sourcePoints.length < 4) {
        onAddPoint([pt.naturalX, pt.naturalY])
      }
    } else {
      // TPS: click adds a source point and matching target point
      onAddPoint([pt.naturalX, pt.naturalY], [pt.naturalX, pt.naturalY])
    }
  }

  const handlePointPointerDown = (
    e: React.PointerEvent,
    type: 'source' | 'target',
    index: number,
  ) => {
    e.stopPropagation()
    if (e.button !== 0) return
    setActiveDrag({ type, index })
    if (typeof (e.target as Element).setPointerCapture === 'function') {
      try {
        ;(e.target as Element).setPointerCapture(e.pointerId)
      } catch {
        // ignore
      }
    }
  }

  const handlePointerMove = (e: React.PointerEvent) => {
    if (!activeDrag) return
    const pt = getSvgPoint(e)

    if (activeDrag.type === 'source') {
      const next = [...sourcePoints]
      next[activeDrag.index] = [pt.naturalX, pt.naturalY]
      onSourcePointsChange(next)
    } else if (activeDrag.type === 'target' && onTargetPointsChange) {
      const next = [...targetPoints]
      next[activeDrag.index] = [pt.naturalX, pt.naturalY]
      onTargetPointsChange(next)
    }
  }

  const handlePointerUp = (e: React.PointerEvent) => {
    if (activeDrag) {
      const wasSourceDrag = activeDrag.type === 'source'
      try {
        if (typeof (e.target as Element).releasePointerCapture === 'function') {
          ;(e.target as Element).releasePointerCapture(e.pointerId)
        }
      } catch {
        // ignore
      }
      setActiveDrag(null)

      if (
        wasSourceDrag &&
        (mode === 'perspective' || mode === 'auto') &&
        sourcePoints.length === 4
      ) {
        try {
          const ordered = orderQuadClockwise(sourcePoints)
          onSourcePointsChange(ordered)
        } catch {
          // ignore
        }
      }
      onDragEnd?.()
    }
  }

  // Generate polygon path for perspective points
  // For 4 points, sort them cyclically around their centroid to ensure
  // a strictly non-self-intersecting convex quadrilateral fill and outline (TL -> TR -> BR -> BL).
  const perspectivePolygonPoints = useMemo(() => {
    if (sourcePoints.length !== 4) {
      return sourcePoints
    }
    const cx =
      (sourcePoints[0][0] + sourcePoints[1][0] + sourcePoints[2][0] + sourcePoints[3][0]) / 4
    const cy =
      (sourcePoints[0][1] + sourcePoints[1][1] + sourcePoints[2][1] + sourcePoints[3][1]) / 4

    return [...sourcePoints].sort((a, b) => {
      const angleA = Math.atan2(a[1] - cy, a[0] - cx)
      const angleB = Math.atan2(b[1] - cy, b[0] - cx)
      return angleA - angleB
    })
  }, [sourcePoints])

  const perspectivePointsStr = perspectivePolygonPoints
    .map(([nx, ny]) => `${nx * scale},${ny * scale}`)
    .join(' ')

  return (
    <svg
      ref={svgRef}
      data-testid="svg-flatten-overlay"
      width={displayWidth}
      height={displayHeight}
      onPointerDown={handleSvgPointerDown}
      onPointerMove={handlePointerMove}
      onPointerUp={handlePointerUp}
      style={{
        position: 'absolute',
        top: 0,
        left: 0,
        width: displayWidth,
        height: displayHeight,
        cursor: 'crosshair',
        userSelect: 'none',
        pointerEvents: 'auto',
        zIndex: 10,
      }}
    >
      {/* PERSPECTIVE OR AUTO MODE */}
      {(mode === 'perspective' || mode === 'auto') && (
        <g>
          {/* Outline / Quad */}
          {sourcePoints.length >= 2 && (
            <polygon
              points={perspectivePointsStr}
              fill={sourcePoints.length === 4 ? 'rgba(16, 185, 129, 0.15)' : 'none'}
              fillRule="nonzero"
              stroke="#10b981"
              strokeWidth="2"
              strokeDasharray={sourcePoints.length === 4 ? undefined : '4 4'}
            />
          )}

          {/* Points & Handles */}
          {sourcePoints.map(([nx, ny], idx) => {
            const dx = nx * scale
            const dy = ny * scale
            const label = PERSPECTIVE_LABELS[idx] || `${idx + 1}`

            return (
              <g
                key={`p-pt-${idx}`}
                transform={`translate(${dx}, ${dy})`}
                onPointerDown={(e) => handlePointPointerDown(e, 'source', idx)}
                style={{ cursor: 'move' }}
              >
                <circle
                  r="12"
                  fill="#10b981"
                  stroke="#ffffff"
                  strokeWidth="2"
                  filter="drop-shadow(0 2px 4px rgba(0,0,0,0.5))"
                />
                <text
                  textAnchor="middle"
                  dy="4"
                  fill="#ffffff"
                  fontSize="10"
                  fontWeight="bold"
                  style={{ pointerEvents: 'none' }}
                >
                  {label}
                </text>
              </g>
            )
          })}
        </g>
      )}

      {/* TPS MODE */}
      {mode === 'tps' && (
        <g>
          {/* Connecting lines between source and target points */}
          {sourcePoints.map(([sx, sy], idx) => {
            const target = targetPoints[idx]
            if (!target) return null
            const [tx, ty] = target
            return (
              <line
                key={`tps-line-${idx}`}
                x1={sx * scale}
                y1={sy * scale}
                x2={tx * scale}
                y2={ty * scale}
                stroke="rgba(245, 158, 11, 0.7)"
                strokeWidth="1.5"
                strokeDasharray="3 3"
              />
            )
          })}

          {/* Target points (destination frame) */}
          {targetPoints.map(([tx, ty], idx) => {
            const dx = tx * scale
            const dy = ty * scale
            return (
              <g
                key={`tps-tgt-${idx}`}
                transform={`translate(${dx}, ${dy})`}
                onPointerDown={(e) => handlePointPointerDown(e, 'target', idx)}
                style={{ cursor: 'move' }}
              >
                <circle
                  r="7"
                  fill="#f59e0b"
                  stroke="#ffffff"
                  strokeWidth="1.5"
                  filter="drop-shadow(0 2px 4px rgba(0,0,0,0.4))"
                />
                <text
                  textAnchor="middle"
                  dy="3"
                  fill="#ffffff"
                  fontSize="8"
                  fontWeight="bold"
                  style={{ pointerEvents: 'none' }}
                >
                  {idx + 1}
                </text>
              </g>
            )
          })}

          {/* Source points (on curved artwork) */}
          {sourcePoints.map(([sx, sy], idx) => {
            const dx = sx * scale
            const dy = sy * scale
            return (
              <g
                key={`tps-src-${idx}`}
                transform={`translate(${dx}, ${dy})`}
                onPointerDown={(e) => handlePointPointerDown(e, 'source', idx)}
                style={{ cursor: 'move' }}
              >
                <circle
                  r="9"
                  fill="#06b6d4"
                  stroke="#ffffff"
                  strokeWidth="2"
                  filter="drop-shadow(0 2px 4px rgba(0,0,0,0.4))"
                />
                <text
                  textAnchor="middle"
                  dy="3"
                  fill="#ffffff"
                  fontSize="8"
                  fontWeight="bold"
                  style={{ pointerEvents: 'none' }}
                >
                  {idx + 1}
                </text>
              </g>
            )
          })}
        </g>
      )}
    </svg>
  )
}
