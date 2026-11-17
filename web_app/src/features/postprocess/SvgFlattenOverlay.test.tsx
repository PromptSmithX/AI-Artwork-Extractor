import { render, screen, fireEvent } from '@testing-library/react'
import { describe, it, expect, vi } from 'vitest'
import { SvgFlattenOverlay } from './SvgFlattenOverlay'

describe('SvgFlattenOverlay', () => {
  it('places and labels 4 points in order (TL, TR, BR, BL) in perspective mode', () => {
    const onAddPoint = vi.fn()
    const onSourcePointsChange = vi.fn()

    const { rerender } = render(
      <SvgFlattenOverlay
        displayWidth={400}
        displayHeight={300}
        naturalWidth={800}
        naturalHeight={600}
        scale={0.5}
        mode="perspective"
        sourcePoints={[]}
        targetPoints={[]}
        onSourcePointsChange={onSourcePointsChange}
        onAddPoint={onAddPoint}
      />,
    )

    const svg = screen.getByTestId('svg-flatten-overlay')

    // Click on canvas to add first point
    fireEvent.pointerDown(svg, { button: 0, clientX: 50, clientY: 50 })
    expect(onAddPoint).toHaveBeenCalledWith([100, 100])

    // Re-render with 4 placed points to verify labels TL, TR, BR, BL
    rerender(
      <SvgFlattenOverlay
        displayWidth={400}
        displayHeight={300}
        naturalWidth={800}
        naturalHeight={600}
        scale={0.5}
        mode="perspective"
        sourcePoints={[
          [100, 100],
          [700, 100],
          [700, 500],
          [100, 500],
        ]}
        targetPoints={[]}
        onSourcePointsChange={onSourcePointsChange}
        onAddPoint={onAddPoint}
      />,
    )

    expect(screen.getByText('TL')).toBeInTheDocument()
    expect(screen.getByText('TR')).toBeInTheDocument()
    expect(screen.getByText('BR')).toBeInTheDocument()
    expect(screen.getByText('BL')).toBeInTheDocument()
  })

  it('drags a point and notifies onSourcePointsChange', () => {
    const onAddPoint = vi.fn()
    const onSourcePointsChange = vi.fn()

    render(
      <SvgFlattenOverlay
        displayWidth={400}
        displayHeight={300}
        naturalWidth={800}
        naturalHeight={600}
        scale={0.5}
        mode="perspective"
        sourcePoints={[[100, 100]]}
        targetPoints={[]}
        onSourcePointsChange={onSourcePointsChange}
        onAddPoint={onAddPoint}
      />,
    )

    const handle = screen.getByText('TL').parentElement!
    fireEvent.pointerDown(handle, { button: 0, clientX: 50, clientY: 50, pointerId: 1 })

    const svg = screen.getByTestId('svg-flatten-overlay')
    fireEvent.pointerMove(svg, { clientX: 80, clientY: 90 })

    expect(onSourcePointsChange).toHaveBeenCalledWith([[160, 180]])
  })

  it('renders both source and target points in TPS mode', () => {
    const onAddPoint = vi.fn()
    const onSourcePointsChange = vi.fn()
    const onTargetPointsChange = vi.fn()

    render(
      <SvgFlattenOverlay
        displayWidth={400}
        displayHeight={300}
        naturalWidth={800}
        naturalHeight={600}
        scale={0.5}
        mode="tps"
        sourcePoints={[[100, 100], [200, 100]]}
        targetPoints={[[110, 110], [210, 110]]}
        onSourcePointsChange={onSourcePointsChange}
        onTargetPointsChange={onTargetPointsChange}
        onAddPoint={onAddPoint}
      />,
    )

    // Should have lines and circles for both sets
    const circles = screen.getByTestId('svg-flatten-overlay').querySelectorAll('circle')
    // 2 source circles + 2 target circles = 4 circles
    expect(circles.length).toBe(4)
  })
})
