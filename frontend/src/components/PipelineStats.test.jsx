import { describe, it, expect, vi } from 'vitest'
import userEvent from '@testing-library/user-event'
import { render, screen } from '@testing-library/react'

import PipelineStats, { reorderedCount } from './PipelineStats'

// Stage 2 re-scores stage 1's candidates with exact cosine in the same embedding
// space, so it can only separate near-ties. Over 5000 caption queries it changed
// the top 10 for one, and over 318 phrase queries for none. Saying so on the
// results page is the point of this component's summary line.

function row(id, retrieval, rerank) {
  return {
    image_id: id,
    filename: `${id}.jpg`,
    retrieval_score: retrieval,
    rerank_score: rerank,
    thumbnail_url: `/media/thumbnails/${id}.jpg`,
  }
}

function results(rows) {
  return { results: rows, total_candidates: 50, retrieval_ms: 66, rerank_ms: 0.3, total_ms: 66.3 }
}

function renderStats(rows) {
  render(
    <PipelineStats
      results={results(rows)}
      topK={10}
      counts={[10, 24, 50]}
      onTopKChange={vi.fn()}
    />
  )
}

describe('reorderedCount', () => {
  it('is zero when stage 2 leaves the order alone', () => {
    const rows = [row('a', 0.33, 0.33), row('b', 0.32, 0.32), row('c', 0.31, 0.31)]

    expect(reorderedCount(results(rows))).toBe(0)
  })

  it('counts the positions stage 2 actually moved', () => {
    // Stage 1 ordered a, b, c. Stage 2 promoted c above b, so two positions moved.
    const rows = [row('a', 0.33, 0.33), row('c', 0.31, 0.325), row('b', 0.32, 0.32)]

    expect(reorderedCount(results(rows))).toBe(2)
  })

  it('handles an empty result set without throwing', () => {
    expect(reorderedCount({ results: [] })).toBe(0)
    expect(reorderedCount({})).toBe(0)
  })
})

describe('the stage 2 summary line', () => {
  it('says plainly that nothing was reordered, which is the usual case', () => {
    renderStats([row('a', 0.33, 0.33), row('b', 0.32, 0.32)])

    const line = screen.getByTestId('stage2-summary')
    expect(line.textContent).toContain('0 of 2')
    expect(line.textContent).toContain('correctness pass')
  })

  it('reports the count when stage 2 does move something', () => {
    renderStats([row('a', 0.33, 0.33), row('c', 0.31, 0.325), row('b', 0.32, 0.32)])

    expect(screen.getByTestId('stage2-summary').textContent).toContain('2 of 3')
  })
})

// The candidate pool. Stage 1 fetches this many and stage 2 can only reorder
// them, so it is the ceiling on everything downstream. Measured with exact
// search on this index: recall@50 89.4%, @100 96.0%, @200 98.7%.

const POOLS = [
  { value: null, label: '50 (default)' },
  { value: 100, label: '100' },
  { value: 200, label: '200' },
]

function renderWithPool(pool, onPoolChange = vi.fn()) {
  render(
    <PipelineStats
      results={results([row('a', 0.33, 0.33)])}
      topK={10}
      counts={[10, 24, 50]}
      onTopKChange={vi.fn()}
      pool={pool}
      pools={POOLS}
      onPoolChange={onPoolChange}
    />
  )
  return onPoolChange
}

describe('the candidate pool picker', () => {
  it('starts on the server default, which is what the reports were measured at', () => {
    renderWithPool(null)

    const select = screen.getByLabelText(/candidates stage 1 retrieves/i)
    expect(select.value).toBe('')
    expect(screen.getByText('50 (default)')).toBeTruthy()
  })

  it('reports a widened pool as a number, not as the default', async () => {
    const user = userEvent.setup()
    const onPoolChange = renderWithPool(null)

    await user.selectOptions(screen.getByLabelText(/candidates stage 1 retrieves/i), '200')

    expect(onPoolChange).toHaveBeenCalledWith(200)
  })

  it('returns to the server default as null rather than as 50', async () => {
    // Sending an explicit 50 and sending nothing are the same search, but only
    // one of them leaves the server free to change its own default.
    const user = userEvent.setup()
    const onPoolChange = renderWithPool(200)

    await user.selectOptions(screen.getByLabelText(/candidates stage 1 retrieves/i), '')

    expect(onPoolChange).toHaveBeenCalledWith(null)
  })

  it('hides the picker when no pool options are supplied', () => {
    render(
      <PipelineStats
        results={results([row('a', 0.33, 0.33)])}
        topK={10}
        counts={[10, 24, 50]}
        onTopKChange={vi.fn()}
      />
    )

    expect(screen.queryByLabelText(/candidates stage 1 retrieves/i)).toBeNull()
  })
})
