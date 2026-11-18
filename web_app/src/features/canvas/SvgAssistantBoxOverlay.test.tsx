import { render, screen } from '@testing-library/react'
import { describe, it, expect } from 'vitest'
import { SvgAssistantBoxOverlay } from './SvgAssistantBoxOverlay'

describe('SvgAssistantBoxOverlay', () => {
  it('renders thin dashed rectangle and AI label when assistantBox is present', () => {
    render(
      <SvgAssistantBoxOverlay
        displayWidth={800}
        displayHeight={600}
        assistantBox={[100, 200, 500, 600]}
      />,
    )

    const overlay = screen.getByTestId('assistant-box-overlay')
    expect(overlay).toBeInTheDocument()
    expect(overlay).toHaveStyle({ pointerEvents: 'none' })

    const rect = screen.getByTestId('assistant-box-rect')
    expect(rect).toBeInTheDocument()
    // x = (100/1000)*800 = 80, y = (200/1000)*600 = 120
    // w = (400/1000)*800 = 320, h = (400/1000)*600 = 240
    expect(rect).toHaveAttribute('x', '80')
    expect(rect).toHaveAttribute('y', '120')
    expect(rect).toHaveAttribute('width', '320')
    expect(rect).toHaveAttribute('height', '240')
    expect(rect).toHaveAttribute('stroke-dasharray', '4 3')

    expect(screen.getByText('AI')).toBeInTheDocument()
  })

  it('renders nothing when assistantBox is null', () => {
    const { container } = render(
      <SvgAssistantBoxOverlay
        displayWidth={800}
        displayHeight={600}
        assistantBox={null}
      />,
    )
    expect(container.firstChild).toBeNull()
  })

  it('renders nothing when assistantBox coordinates produce zero width or height', () => {
    const { container } = render(
      <SvgAssistantBoxOverlay
        displayWidth={800}
        displayHeight={600}
        assistantBox={[200, 200, 200, 200]}
      />,
    )
    expect(container.firstChild).toBeNull()
  })
})
