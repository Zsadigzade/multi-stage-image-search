import { describe, it, expect, vi, beforeEach } from 'vitest'
import { render, screen, waitFor } from '@testing-library/react'
import userEvent from '@testing-library/user-event'
import { QueryClient, QueryClientProvider } from '@tanstack/react-query'

import QueryBreakdown from './QueryBreakdown'
import { retrieveText } from '../services/api'

vi.mock('../services/api', () => ({ retrieveText: vi.fn() }))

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
    retrieveText.mockResolvedValue(rows('a'))

    renderBreakdown(['dog', 'couch'])

    await waitFor(() => expect(retrieveText).toHaveBeenCalledTimes(2))
    expect(retrieveText).toHaveBeenCalledWith('dog', 10)
    expect(retrieveText).toHaveBeenCalledWith('couch', 10)
  })

  it('names the compositional gap when the terms share no results', async () => {
    retrieveText.mockImplementation((term) =>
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
    retrieveText.mockImplementation((term) =>
      Promise.resolve(term === 'dog' ? rows('shared', 'd2') : rows('shared', 'c2'))
    )

    renderBreakdown(['dog', 'couch'])

    await waitFor(() =>
      expect(screen.getByTestId('breakdown-overlap').textContent).toContain('1 image')
    )
  })

  it('outlines only the shared images', async () => {
    retrieveText.mockImplementation((term) =>
      Promise.resolve(term === 'dog' ? rows('shared', 'd2') : rows('shared', 'c2'))
    )

    renderBreakdown(['dog', 'couch'])

    await waitFor(() => expect(screen.getAllByAltText('shared.jpg')).toHaveLength(2))
    for (const img of screen.getAllByAltText('shared.jpg')) {
      expect(img.className).toContain('ring-paper')
    }
    expect(screen.getByAltText('d2.jpg').className).not.toContain('ring-paper')
  })

  it('reports a failed term instead of showing it as empty', async () => {
    retrieveText.mockImplementation((term) =>
      term === 'dog' ? Promise.reject(new Error('boom')) : Promise.resolve(rows('c1'))
    )

    renderBreakdown(['dog', 'couch'])

    await waitFor(() => expect(screen.getByText('failed')).toBeTruthy())
  })

  it('can be dismissed', async () => {
    retrieveText.mockResolvedValue(rows('a'))
    const user = userEvent.setup()
    const { onClose } = renderBreakdown()

    await user.click(screen.getByRole('button', { name: /close the breakdown/i }))

    expect(onClose).toHaveBeenCalledTimes(1)
  })
  it('does not conclude the compositional gap when a term never returned', async () => {
    // An errored query is not pending, so the panel counted an all-failed state as
    // settled and printed 'each concept is retrieved well on its own' from zero rows,
    // directly beneath rows reading 'failed'.
    retrieveText.mockRejectedValue(Object.assign(new Error('rate limited'), {
      response: { status: 429 },
    }))

    renderBreakdown(['dog', 'couch'])

    await waitFor(() => expect(screen.getByTestId('breakdown-incomparable')).toBeTruthy())
    expect(screen.queryByTestId('breakdown-overlap')).toBeNull()
    expect(screen.getByTestId('breakdown-incomparable').textContent).toContain(
      'cannot be compared',
    )
  })

  it('does not conclude the compositional gap when a term returned nothing', async () => {
    retrieveText.mockImplementation((term) =>
      Promise.resolve({ results: term === 'dog' ? [{ image_id: 'a', thumbnail_url: '/a.jpg', rerank_score: 0.3 }] : [] }),
    )

    renderBreakdown(['dog', 'couch'])

    await waitFor(() => expect(screen.getByTestId('breakdown-incomparable')).toBeTruthy())
    expect(screen.queryByTestId('breakdown-overlap')).toBeNull()
  })
})
