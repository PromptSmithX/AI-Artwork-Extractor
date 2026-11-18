import { render, screen, act } from '@testing-library/react'
import { describe, it, expect, beforeEach } from 'vitest'
import { CanvasArea } from './CanvasArea'
import { useAppStore } from '../../state/store'

describe('CanvasArea', () => {
  const dummyImage = {
    file: new File([''], 'test.png', { type: 'image/png' }),
    url: 'blob:test-image',
    naturalWidth: 1000,
    naturalHeight: 800,
  }

  beforeEach(() => {
    act(() => {
      useAppStore.setState({
        image: dummyImage,
        assistantBox: null,
        box: null,
        mode: 'text',
      })
    })
  })

  it('renders the AI box only when assistantBox is present', () => {
    const { rerender } = render(<CanvasArea />)

    // Without assistantBox: no AI box overlay
    expect(screen.queryByTestId('assistant-box-overlay')).not.toBeInTheDocument()
    expect(screen.queryByText('AI')).not.toBeInTheDocument()

    // Set assistantBox in store
    act(() => {
      useAppStore.setState({ assistantBox: [200, 150, 700, 650] })
    })
    rerender(<CanvasArea />)

    // With assistantBox: AI box overlay and label are present
    expect(screen.getByTestId('assistant-box-overlay')).toBeInTheDocument()
    expect(screen.getByText('AI')).toBeInTheDocument()
  })
})
