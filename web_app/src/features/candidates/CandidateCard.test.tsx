import { render, screen, fireEvent } from '@testing-library/react'
import { describe, it, expect, vi } from 'vitest'
import { CandidateCard } from './CandidateCard'
import { createMockCandidates } from '../../dev/mockStore'

describe('CandidateCard', () => {
  it('renders score percentage, dimensions, and responds to click', () => {
    const candidate = createMockCandidates()[0]
    const onSelect = vi.fn()

    render(<CandidateCard candidate={candidate} isSelected={false} onSelect={onSelect} />)

    expect(screen.getByText('#0')).toBeInTheDocument()
    expect(screen.getByText('94.2%')).toBeInTheDocument()
    expect(screen.getByText('480 × 460 px')).toBeInTheDocument()

    fireEvent.click(screen.getByRole('button'))
    expect(onSelect).toHaveBeenCalledTimes(1)
  })

  it('renders sources hint and rank_score when present', () => {
    const baseCandidate = createMockCandidates()[0]
    const candidateWithSources = {
      ...baseCandidate,
      meta: {
        ...baseCandidate.meta,
        sources: ['letters', '[box]'],
        rank_score: 0.98,
      },
    }

    render(<CandidateCard candidate={candidateWithSources} isSelected={false} onSelect={vi.fn()} />)

    expect(screen.getByText('letters · [box]')).toBeInTheDocument()
    expect(screen.getByText('★ 0.98')).toBeInTheDocument()
  })

  it('renders "Gộp nhiều phần" for union candidate sources', () => {
    const baseCandidate = createMockCandidates()[0]
    const unionCandidate = {
      ...baseCandidate,
      meta: {
        ...baseCandidate.meta,
        sources: ['[union]'],
      },
    }

    render(<CandidateCard candidate={unionCandidate} isSelected={false} onSelect={vi.fn()} />)

    expect(screen.getByText('Gộp nhiều phần')).toBeInTheDocument()
  })
})
