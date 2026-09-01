import { describe, it, expect, vi } from 'vitest'
import { render, screen } from '@testing-library/react'
import userEvent from '@testing-library/user-event'

import ImageCard from './ImageCard'

// The card has carried `cursor-pointer` since it was written but never had an
// onClick, so it advertised an interaction it did not have. Clicking a result
// now opens the preview.

const RESULT = {
  image_id: '000000391895',
  filename: '000000391895.jpg',
  retrieval_score: 0.31,
  rerank_score: 0.31,
  thumbnail_url: '/media/thumbnails/000000391895.jpg',
  full_url: '/media/images/000000391895.jpg',
}

function renderCard(props = {}) {
  const handlers = {
    onOpenPreview: vi.fn(),
    onOpenHeatmap: vi.fn(),
    onSimilarSearch: vi.fn(),
  }
  render(<ImageCard result={RESULT} query="a dog" {...handlers} {...props} />)
  return handlers
}

describe('ImageCard opens the preview', () => {
  it('calls onOpenPreview with the result when the image is clicked', async () => {
    const user = userEvent.setup()
    const { onOpenPreview } = renderCard()

    await user.click(screen.getByRole('button', { name: /preview 000000391895\.jpg/i }))

    expect(onOpenPreview).toHaveBeenCalledTimes(1)
    expect(onOpenPreview).toHaveBeenCalledWith(RESULT)
  })

  it('does not open the preview when the Similar action is used', async () => {
    // The actions sit on top of the image. Without stopPropagation, one click
    // would fire an action and open the preview over the top of it.
    const user = userEvent.setup()
    const { onOpenPreview, onSimilarSearch } = renderCard()

    await user.click(screen.getByRole('button', { name: /similar/i }))

    expect(onSimilarSearch).toHaveBeenCalledWith(RESULT)
    expect(onOpenPreview).not.toHaveBeenCalled()
  })

  it('does not open the preview when the Heatmap action is used', async () => {
    const user = userEvent.setup()
    const { onOpenPreview, onOpenHeatmap } = renderCard()

    await user.click(screen.getByRole('button', { name: /heatmap/i }))

    expect(onOpenHeatmap).toHaveBeenCalledWith(RESULT)
    expect(onOpenPreview).not.toHaveBeenCalled()
  })
})

// The score badge used to render `value * 100` with a percent sign. Cross-modal
// CLIP cosine does not span 0..1: measured on this index a nonsense text query
// scores about 0.24 and a good match about 0.34, so every card on a page showed
// within a point or two of the same number and a meaningless query still read
// 24%. The card now shows the raw cosine, scaled against measured anchors.

const ANCHORS = {
  text: { floor: 0.24, ceiling: 0.34 },
  image: { floor: 0.47, ceiling: 0.92 },
}

describe('ImageCard reports the score honestly', () => {
  it('shows the raw cosine rather than a percentage', () => {
    renderCard({ scoreScale: { anchors: ANCHORS, mode: 'text' } })

    expect(screen.getByText('0.310')).toBeTruthy()
    expect(screen.queryByText(/31%/)).toBeNull()
  })

  it('prints one score, not the same number twice', () => {
    // Stage 2 re-scores in the same embedding space, so on this index the two
    // numbers are identical on almost every card. Showing both spent half the
    // footer restating one value and truncated the filename to an ellipsis.
    renderCard({ scoreScale: { anchors: ANCHORS, mode: 'text' } })

    expect(screen.getAllByText('0.310')).toHaveLength(1)
    expect(screen.getByText('000000391895.jpg')).toBeTruthy()
  })

  it('says in the tooltip when stage 2 changed nothing', () => {
    renderCard({ scoreScale: { anchors: ANCHORS, mode: 'text' } })

    expect(screen.getByTitle(/stage 2 left it unchanged/i)).toBeTruthy()
  })

  it('shows both stages once stage 2 actually moves a score', () => {
    render(
      <ImageCard
        result={{ ...RESULT, retrieval_score: 0.29, rerank_score: 0.31 }}
        query="a dog"
        scoreScale={{ anchors: ANCHORS, mode: 'text' }}
        onOpenPreview={vi.fn()}
        onOpenHeatmap={vi.fn()}
        onSimilarSearch={vi.fn()}
      />
    )

    expect(screen.getByTitle(/stage 1 0\.2900 → stage 2 0\.3100/)).toBeTruthy()
  })

  it('draws no bar at all when no anchors were shipped', () => {
    // A deployment can ship without reports/. Drawing an unscaled bar would put a
    // reading on screen that nobody measured.
    const { container } = render(
      <ImageCard
        result={RESULT}
        query="a dog"
        scoreScale={{ anchors: null, mode: 'text' }}
        onOpenPreview={vi.fn()}
        onOpenHeatmap={vi.fn()}
        onSimilarSearch={vi.fn()}
      />
    )

    expect(container.querySelectorAll('span.rounded-full.bg-gray-800').length).toBe(0)
    expect(screen.getByText('0.310')).toBeTruthy()
  })

  it('marks a strong text match, which the old 0.9 threshold never could', () => {
    // `rerank_score >= 0.9` was unreachable for every text search ever run: the
    // highest cosine measured anywhere on this index is 0.34. The star was dead
    // code, and a threshold on the measured scale is what brings it back.
    const strong = { ...RESULT, retrieval_score: 0.335, rerank_score: 0.335 }
    render(
      <ImageCard
        result={strong}
        query="a dog"
        scoreScale={{ anchors: ANCHORS, mode: 'text' }}
        onOpenPreview={vi.fn()}
        onOpenHeatmap={vi.fn()}
        onSimilarSearch={vi.fn()}
      />
    )

    expect(screen.getByTestId('strong-match')).toBeTruthy()
  })

  it('does not mark a weak match as strong', () => {
    const weak = { ...RESULT, retrieval_score: 0.25, rerank_score: 0.25 }
    render(
      <ImageCard
        result={weak}
        query="a dog"
        scoreScale={{ anchors: ANCHORS, mode: 'text' }}
        onOpenPreview={vi.fn()}
        onOpenHeatmap={vi.fn()}
        onSimilarSearch={vi.fn()}
      />
    )

    expect(screen.queryByTestId('strong-match')).toBeNull()
  })

  it('does not read an image-mode score on the text scale', () => {
    // 0.50 is a poor image-to-image match and far above any text score. Sharing
    // one scale would render it as a perfect result.
    const imageResult = { ...RESULT, retrieval_score: 0.5, rerank_score: 0.5 }
    render(
      <ImageCard
        result={imageResult}
        query=""
        scoreScale={{ anchors: ANCHORS, mode: 'similar' }}
        onOpenPreview={vi.fn()}
        onOpenHeatmap={vi.fn()}
        onSimilarSearch={vi.fn()}
      />
    )

    expect(screen.queryByTestId('strong-match')).toBeNull()
  })
})
