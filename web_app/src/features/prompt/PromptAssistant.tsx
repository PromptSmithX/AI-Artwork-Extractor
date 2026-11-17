import React, { useState } from 'react'
import type { ScopePreference } from '../../core/types'
import { ApiError } from '../../core/api/errors'
import { useAppStore } from '../../state/store'
import { Button } from '../../components/Button'
import { useToast } from '../../components/useToast'

export interface PromptAssistantProps {
  className?: string
  style?: React.CSSProperties
}

export const PromptAssistant: React.FC<PromptAssistantProps> = ({ className = '', style }) => {
  const image = useAppStore((s) => s.image)
  const userRequest = useAppStore((s) => s.userRequest)
  const setUserRequest = useAppStore((s) => s.setUserRequest)
  const scopePreference = useAppStore((s) => s.scopePreference)
  const setScopePreference = useAppStore((s) => s.setScopePreference)
  const suggestStatus = useAppStore((s) => s.suggestStatus)
  const segmentStatus = useAppStore((s) => s.segmentStatus)
  const askAssistant = useAppStore((s) => s.askAssistant)
  const autoExtract = useAppStore((s) => s.autoExtract)
  const health = useAppStore((s) => s.health)
  const { showToast, showApiErrorToast } = useToast()

  const [isAutoExtracting, setIsAutoExtracting] = useState(false)

  const isAvailable = health?.prompt_assistant_available ?? true
  const isSuggesting = suggestStatus === 'loading'
  const isSegmenting = segmentStatus === 'loading'
  const isBusy = isSuggesting || isSegmenting

  const handleAsk = async () => {
    if (!image) {
      showToast({
        title: 'Chưa có ảnh',
        message: 'Vui lòng upload ảnh sản phẩm trước khi hỏi Qwen Assistant.',
        kind: 'warning',
      })
      return
    }

    if (isBusy) return

    try {
      await askAssistant()
      const err = useAppStore.getState().suggestError
      if (err) {
        showApiErrorToast(err.kind, err.detail || err.message)
      }
    } catch (err: unknown) {
      if (err instanceof ApiError) {
        showApiErrorToast(err.kind, err.detail || err.message)
      } else {
        showToast({
          title: 'Lỗi Prompt Assistant',
          message: err instanceof Error ? err.message : 'Không thể kết nối tới Qwen',
          kind: 'error',
        })
      }
    }
  }

  const handleAutoExtract = async () => {
    if (!image) {
      showToast({
        title: 'Chưa có ảnh',
        message: 'Vui lòng upload ảnh sản phẩm trước khi tự tách artwork.',
        kind: 'warning',
      })
      return
    }

    if (isBusy) return

    setIsAutoExtracting(true)
    try {
      await autoExtract()
      const sError = useAppStore.getState().suggestError
      const segError = useAppStore.getState().segmentError
      if (sError) {
        showApiErrorToast(sError.kind, sError.detail || sError.message)
      } else if (segError) {
        showApiErrorToast(segError.kind, segError.detail || segError.message)
      }
    } catch (err: unknown) {
      if (err instanceof ApiError) {
        showApiErrorToast(err.kind, err.detail || err.message)
      } else {
        showToast({
          title: 'Lỗi',
          message: err instanceof Error ? err.message : 'Đã có lỗi xảy ra',
          kind: 'error',
        })
      }
    } finally {
      setIsAutoExtracting(false)
    }
  }

  return (
    <div
      className={`app-prompt-assistant ${className}`}
      style={{
        display: 'flex',
        flexDirection: 'column',
        gap: '10px',
        padding: '12px',
        background: 'var(--bg-canvas)',
        border: '1px solid var(--border-subtle)',
        borderRadius: 'var(--radius-md)',
        ...style,
      }}
    >
      <div style={{ display: 'flex', alignItems: 'center', justifyContent: 'space-between' }}>
        <div style={{ display: 'flex', alignItems: 'center', gap: '6px' }}>
          <span
            style={{
              width: '6px',
              height: '6px',
              borderRadius: '50%',
              background: isAvailable ? 'var(--status-blue)' : 'var(--text-muted)',
            }}
          />
          <span style={{ fontSize: '11px', fontWeight: 600, color: 'var(--text-secondary)' }}>
            PROMPT ASSISTANT (QWEN-VL)
          </span>
        </div>
        <span style={{ fontSize: '10px', color: 'var(--text-muted)' }}>
          {isAvailable ? 'Tiếng Việt → English SAM' : 'Tạm tắt'}
        </span>
      </div>

      {/* Textarea */}
      <div style={{ display: 'flex', flexDirection: 'column', gap: '4px' }}>
        <textarea
          rows={3}
          value={userRequest}
          onChange={(e) => setUserRequest(e.target.value)}
          placeholder="Để trống để AI tự chọn artwork, hoặc mô tả thứ cần tách"
          disabled={isBusy}
          style={{
            width: '100%',
            resize: 'vertical',
            fontSize: '12px',
            lineHeight: 1.4,
            boxSizing: 'border-box',
          }}
        />
      </div>

      {/* Scope Preference Select & Action Buttons */}
      <div style={{ display: 'flex', gap: '8px', alignItems: 'center' }}>
        <select
          value={scopePreference}
          onChange={(e) => setScopePreference(e.target.value as ScopePreference)}
          disabled={isBusy}
          style={{ flex: 1, fontSize: '11px', height: '28px' }}
        >
          <option value="auto">Phạm vi: Tự động (Auto)</option>
          <option value="entire_patch">Toàn bộ patch (gồm viền)</option>
          <option value="inner_artwork">Chỉ artwork bên trong</option>
          <option value="individual_decoration">Họa tiết độc lập</option>
        </select>

        <Button
          variant="primary"
          size="sm"
          loading={isAutoExtracting || (isBusy && isAutoExtracting)}
          disabled={!image || isBusy}
          onClick={handleAutoExtract}
          icon={
            <svg width="12" height="12" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2.5" strokeLinecap="round" strokeLinejoin="round">
              <polygon points="5 3 19 12 5 21 5 3"/>
            </svg>
          }
        >
          Tự tách
        </Button>

        <Button
          variant="secondary"
          size="sm"
          loading={isSuggesting && !isAutoExtracting}
          disabled={!image || isBusy}
          onClick={handleAsk}
          icon={
            <svg width="12" height="12" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2" strokeLinecap="round" strokeLinejoin="round">
              <path d="M12 2v4M12 18v4M4.93 4.93l2.83 2.83M16.24 16.24l2.83 2.83M2 12h4M18 12h4M4.93 19.07l2.83-2.83M16.24 7.76l2.83-2.83"/>
            </svg>
          }
        >
          Hỏi Qwen
        </Button>
      </div>
    </div>
  )
}
