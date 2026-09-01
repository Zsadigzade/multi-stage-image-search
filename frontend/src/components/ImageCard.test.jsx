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
