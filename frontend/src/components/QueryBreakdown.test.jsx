import { describe, it, expect, vi, beforeEach } from 'vitest'
import { render, screen, waitFor } from '@testing-library/react'
import userEvent from '@testing-library/user-event'
import { QueryClient, QueryClientProvider } from '@tanstack/react-query'

import QueryBreakdown from './QueryBreakdown'
import { searchText } from '../services/api'

vi.mock('../services/api', () => ({ searchText: vi.fn() }))

// The panel exists to make one measured weakness visible: P@10 is 86.3% on single
// nouns and 15.1% on pairs like `dog and couch`. CLIP encodes the whole query as
// one vector, so a compound query lands between its concepts instead of at their
// intersection. Searching each term separately and marking the overlap shows that.

function rows(...ids) {
  return {
    results: ids.map((id) => ({
      image_id: id,
      filename: `${id}.jpg`,
      thumbnail_url: `/media/thumbnails/${id}.jpg`,
      rerank_score: 0.31,
    })),
  }
}

function renderBreakdown(terms = ['dog', 'couch']) {
  const client = new QueryClient({ defaultOptions: { queries: { retry: false } } })
  const onClose = vi.fn()
  render(
    <QueryClientProvider client={client}>
      <QueryBreakdown terms={terms} onClose={onClose} />
    </QueryClientProvider>
  )
  return { onClose }
}

beforeEach(() => {
  vi.clearAllMocks()
})

describe('QueryBreakdown', () => {
  it('runs one search per term, and only when it is rendered', async () => {
    // Each term is a full search. Doing this automatically would triple the cost
    // and the rate-limit budget of every compound query.
    searchText.mockResolvedValue(rows('a'))

    renderBreakdown(['dog', 'couch'])

    await waitFor(() => expect(searchText).toHaveBeenCalledTimes(2))
    expect(searchText).toHaveBeenCalledWith('dog', 10)
    expect(searchText).toHaveBeenCalledWith('couch', 10)
  })

  it('names the compositional gap when the terms share no results', async () => {
    // The usual outcome on this index, and the thing worth showing.
    searchText.mockImplementation((term) =>
      Promise.resolve(term === 'dog' ? rows('d1', 'd2') : rows('c1', 'c2'))
    )

    renderBreakdown(['dog', 'couch'])

    await waitFor(() =>
      expect(screen.getByTestId('breakdown-overlap').textContent).toContain('No image')
    )
    expect(screen.getByTestId('breakdown-overlap').textContent).toContain(
      'compositional gap'
    )
  })

  it('counts the images that came back for more than one term', async () => {
    searchText.mockImplementation((term) =>
      Promise.resolve(term === 'dog' ? rows('shared', 'd2') : rows('shared', 'c2'))
    )

    renderBreakdown(['dog', 'couch'])

    await waitFor(() =>
      expect(screen.getByTestId('breakdown-overlap').textContent).toContain('1 image')
    )
  })

  it('outlines only the shared images', async () => {
    searchText.mockImplementation((term) =>
      Promise.resolve(term === 'dog' ? rows('shared', 'd2') : rows('shared', 'c2'))
    )

    renderBreakdown(['dog', 'couch'])

    await waitFor(() => expect(screen.getAllByAltText('shared.jpg')).toHaveLength(2))
    for (const img of screen.getAllByAltText('shared.jpg')) {
      expect(img.className).toContain('ring-primary-400')
    }
    expect(screen.getByAltText('d2.jpg').className).not.toContain('ring-primary-400')
  })

  it('reports a failed term instead of showing it as empty', async () => {
    // An empty row and a failed row look identical otherwise, and one of them is
    // a result while the other is a missing measurement.
    searchText.mockImplementation((term) =>
      term === 'dog' ? Promise.reject(new Error('boom')) : Promise.resolve(rows('c1'))
    )

    renderBreakdown(['dog', 'couch'])

    await waitFor(() => expect(screen.getByText('failed')).toBeTruthy())
  })

  it('can be dismissed', async () => {
    searchText.mockResolvedValue(rows('a'))
    const user = userEvent.setup()
    const { onClose } = renderBreakdown()

    await user.click(screen.getByRole('button', { name: /close the breakdown/i }))

    expect(onClose).toHaveBeenCalledTimes(1)
  })
})
