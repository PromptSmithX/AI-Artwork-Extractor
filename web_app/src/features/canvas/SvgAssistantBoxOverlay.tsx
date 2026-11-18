import React from 'react'

export interface SvgAssistantBoxOverlayProps {
  displayWidth: number
  displayHeight: number
  assistantBox: [number, number, number, number] | number[] | null
}

export const SvgAssistantBoxOverlay: React.FC<SvgAssistantBoxOverlayProps> = ({
  displayWidth,
  displayHeight,
  assistantBox,
}) => {
  if (!assistantBox || assistantBox.length !== 4) return null

  const [x1, y1, x2, y2] = assistantBox
  const left = (Math.min(x1, x2) / 1000) * displayWidth
  const top = (Math.min(y1, y2) / 1000) * displayHeight
  const width = (Math.abs(x2 - x1) / 1000) * displayWidth
  const height = (Math.abs(y2 - y1) / 1000) * displayHeight

  if (width <= 0 || height <= 0) return null

  const badgeY = top >= 18 ? top - 4 : top + 16

  return (
    <svg
      data-testid="assistant-box-overlay"
      width={displayWidth}
      height={displayHeight}
      style={{
        position: 'absolute',
        top: 0,
        left: 0,
        width: displayWidth,
        height: displayHeight,
        pointerEvents: 'none',
        userSelect: 'none',
      }}
    >
      {/* AI Artwork Box (thin dashed rectangle) */}
      <rect
        data-testid="assistant-box-rect"
        x={left}
        y={top}
        width={width}
        height={height}
        fill="rgba(16, 185, 129, 0.08)"
        stroke="#10b981"
        strokeWidth="1.5"
        strokeDasharray="4 3"
      />

      {/* AI Label badge */}
      <g transform={`translate(${left}, ${badgeY})`}>
        <rect
          x="0"
          y="-14"
          width="22"
          height="14"
          rx="2"
          fill="#10b981"
        />
        <text
          x="11"
          y="-3"
          fill="#ffffff"
          fontSize="9"
          fontFamily="var(--font-mono, monospace)"
          fontWeight="bold"
          textAnchor="middle"
        >
          AI
        </text>
      </g>
    </svg>
  )
}
