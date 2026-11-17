import { render, screen, fireEvent, act } from '@testing-library/react'
import { describe, it, expect, beforeEach, vi } from 'vitest'
import { PromptAssistant } from './PromptAssistant'
import { ToastProvider } from '../../components/Toast'
import { useAppStore } from '../../state/store'
import { initializeMockStore } from '../../dev/mockStore'

describe('PromptAssistant component', () => {
  const dummyImage = {
    file: new File([''], 'sample.png', { type: 'image/png' }),
    url: 'blob:sample',
    naturalWidth: 800,
    naturalHeight: 600,
  }

  function renderWithToast() {
    return render(
      <ToastProvider>
        <PromptAssistant />
      </ToastProvider>,
    )
  }

  beforeEach(() => {
    initializeMockStore()
    useAppStore.setState({
      image: null,
      userRequest: '',
      suggestStatus: 'idle',
      segmentStatus: 'idle',
    })
  })

  it('disables both buttons when no image is loaded', () => {
    renderWithToast()
    const askButton = screen.getByRole('button', { name: /Hỏi Qwen/i })
    const autoButton = screen.getByRole('button', { name: /Tự tách/i })

    expect(askButton).toBeDisabled()
    expect(autoButton).toBeDisabled()
  })

  it('enables Hỏi Qwen and Tự tách when image is loaded, even if request is empty', () => {
    useAppStore.setState({
      image: dummyImage,
      userRequest: '',
    })

    renderWithToast()
    const askButton = screen.getByRole('button', { name: /Hỏi Qwen/i })
    const autoButton = screen.getByRole('button', { name: /Tự tách/i })

    expect(askButton).not.toBeDisabled()
    expect(autoButton).not.toBeDisabled()
  })

  it('disables buttons when assistant request is running', () => {
    useAppStore.setState({
      image: dummyImage,
      suggestStatus: 'loading',
    })

    renderWithToast()
    const askButton = screen.getByRole('button', { name: /Hỏi Qwen/i })
    const autoButton = screen.getByRole('button', { name: /Tự tách/i })

    expect(askButton).toBeDisabled()
    expect(autoButton).toBeDisabled()
  })

  it('disables buttons when segmentation is running', () => {
    useAppStore.setState({
      image: dummyImage,
      segmentStatus: 'loading',
    })

    renderWithToast()
    const askButton = screen.getByRole('button', { name: /Hỏi Qwen/i })
    const autoButton = screen.getByRole('button', { name: /Tự tách/i })

    expect(askButton).toBeDisabled()
    expect(autoButton).toBeDisabled()
  })

  it('renders updated placeholder hinting that textarea can be left empty', () => {
    renderWithToast()
    const textarea = screen.getByPlaceholderText(/Để trống để AI tự chọn artwork, hoặc mô tả thứ cần tách/i)
    expect(textarea).toBeInTheDocument()
  })

  it('clicking Hỏi Qwen calls askAssistant', async () => {
    const askAssistantSpy = vi.fn().mockResolvedValue(undefined)
    useAppStore.setState({
      image: dummyImage,
      userRequest: '',
      askAssistant: askAssistantSpy,
    })

    renderWithToast()
    const askButton = screen.getByRole('button', { name: /Hỏi Qwen/i })
    await act(async () => {
      fireEvent.click(askButton)
    })

    expect(askAssistantSpy).toHaveBeenCalledTimes(1)
  })

  it('clicking Tự tách calls autoExtract', async () => {
    const autoExtractSpy = vi.fn().mockResolvedValue(undefined)
    useAppStore.setState({
      image: dummyImage,
      userRequest: '',
      autoExtract: autoExtractSpy,
    })

    renderWithToast()
    const autoButton = screen.getByRole('button', { name: /Tự tách/i })
    await act(async () => {
      fireEvent.click(autoButton)
    })

    expect(autoExtractSpy).toHaveBeenCalledTimes(1)
  })
})
