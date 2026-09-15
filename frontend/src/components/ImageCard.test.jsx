import { describe, it, expect, vi } from 'vitest'
import { render, screen } from '@testing-library/react'
import userEvent from '@testing-library/user-event'

import ImageCard from './ImageCard'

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

// jsdom does no layout, so these pin the classes that fixed it. On a 407 px phone the
// grid is two columns of about 180 px, and the caption needed about 216: every card's
// actions ran past its edge. The label stays for screen readers through aria-label.
describe('ImageCard fits a phone-width column', () => {
  it('shows the Inspect label only from the sm breakpoint up', () => {
    renderCard()

    const inspect = screen.getByRole('button', { name: /inspect 000000391895\.jpg/i })

    expect(inspect.querySelector('span')).toHaveClass('hidden', 'sm:inline')
  })

  it('narrows the score bar below the sm breakpoint', () => {
    renderCard({ scoreScale: { anchors: { text: { floor: 0.2, ceiling: 0.4 } }, mode: 'text' } })

    expect(screen.getByRole('img', { name: /per cent of the measured range/ })).toHaveClass('w-8', 'sm:w-12')
  })
})

describe('ImageCard opens the preview', () => {
  it('calls onOpenPreview with the result when the image is clicked', async () => {
    const user = userEvent.setup()
    const { onOpenPreview } = renderCard()

    await user.click(screen.getByRole('button', { name: /preview 000000391895\.jpg/i }))

    expect(onOpenPreview).toHaveBeenCalledTimes(1)
    expect(onOpenPreview).toHaveBeenCalledWith(RESULT)
  })

  it('does not open the preview when the Similar action is used', async () => {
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
    renderCard({ scoreScale: { anchors: ANCHORS, mode: 'text' } })

    expect(screen.getAllByText('0.310')).toHaveLength(1)
  })

  it('keeps the frame identifiable without printing its filename on the sheet', () => {
    renderCard({ rank: 7, scoreScale: { anchors: ANCHORS, mode: 'text' } })

    expect(screen.queryByText('000000391895.jpg')).toBeNull()
    expect(screen.getByAltText('000000391895.jpg')).toBeTruthy()
    expect(screen.getByText('07')).toBeTruthy()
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

    expect(container.querySelectorAll('span.rounded-full.bg-ink-800').length).toBe(0)
    expect(screen.getByText('0.310')).toBeTruthy()
  })

  it('marks a strong text match, which the old 0.9 threshold never could', () => {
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
