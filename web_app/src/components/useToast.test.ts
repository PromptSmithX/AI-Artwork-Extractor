import { describe, expect, it } from 'vitest'
import { formatApiErrorMessage } from './useToast'

describe('formatApiErrorMessage', () => {
  it('formats assistant_bad_output without detail', () => {
    const msg = formatApiErrorMessage('assistant_bad_output')
    expect(msg).toBe('Prompt Assistant trả về phản hồi không hợp lệ. Vui lòng thử lại.')
  })

  it('formats assistant_bad_output with detail', () => {
    const detail = 'Unbalanced braces in JSON object (output truncated at max_new_tokens=448)'
    const msg = formatApiErrorMessage('assistant_bad_output', detail)
    expect(msg).toBe(
      `Prompt Assistant trả về phản hồi không hợp lệ. Vui lòng thử lại. (${detail})`,
    )
  })

  it('formats assistant_bad_output with empty or whitespace detail as default', () => {
    expect(formatApiErrorMessage('assistant_bad_output', '')).toBe(
      'Prompt Assistant trả về phản hồi không hợp lệ. Vui lòng thử lại.',
    )
    expect(formatApiErrorMessage('assistant_bad_output', '   ')).toBe(
      'Prompt Assistant trả về phản hồi không hợp lệ. Vui lòng thử lại.',
    )
  })

  it('formats assistant_unavailable without detail', () => {
    const msg = formatApiErrorMessage('assistant_unavailable')
    expect(msg).toBe('Prompt Assistant tạm thời không khả dụng — dùng prompt thủ công.')
  })

  it('formats assistant_unavailable with detail', () => {
    const detail = 'Insufficient VRAM (3.2 GB < 5.0 GB)'
    const msg = formatApiErrorMessage('assistant_unavailable', detail)
    expect(msg).toBe(
      `Prompt Assistant tạm thời không khả dụng — dùng prompt thủ công. (${detail})`,
    )
  })

  it('formats other error kinds correctly', () => {
    expect(formatApiErrorMessage('disconnected')).toContain('Không thể kết nối')
    expect(formatApiErrorMessage('auth')).toContain('Lỗi xác thực')
    expect(formatApiErrorMessage('busy')).toContain('Server đang bận')
    expect(formatApiErrorMessage('too_large')).toContain('File ảnh quá lớn')
    expect(formatApiErrorMessage('unsupported_media')).toContain('Định dạng file không hỗ trợ')
    expect(formatApiErrorMessage('validation', 'Missing field')).toBe('Dữ liệu không hợp lệ: Missing field')
    expect(formatApiErrorMessage('sam_unavailable')).toContain('SAM 3 chưa sẵn sàng')
  })
})
