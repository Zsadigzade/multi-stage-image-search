import { describe, it, expect, vi, beforeEach } from 'vitest'
import { render, screen, waitFor } from '@testing-library/react'
import userEvent from '@testing-library/user-event'
import { QueryClient, QueryClientProvider } from '@tanstack/react-query'

import ImagePreviewModal from './ImagePreviewModal'
import { getHeatmap } from '../services/api'

vi.mock('../services/api', () => ({ getHeatmap: vi.fn() }))

// A 1x1 JPEG is enough, nothing here looks at the pixels.
const FAKE_B64 = '/9j/4AAQSkZJRg=='

function renderModal(target, stats) {
  const client = new QueryClient({
    defaultOptions: { queries: { retry: false } },
  })
  return render(
    <QueryClientProvider client={client}>
      <ImagePreviewModal target={target} stats={stats} onClose={() => {}} />
    </QueryClientProvider>
  )
}

const TARGET = {
  imageId: 'img7',
  filename: 'img7.jpg',
  thumbnailUrl: '/media/thumbnails/img7.jpg',
  fullUrl: '/media/images/img7.jpg',
  query: 'a dog on a couch',
}

const STATS = {
  retrieval_model: 'ViT-B/32',
  heatmap: {
    method: 'Grad-CAM',
    depth_fraction: 0.75,
    patch_grid: [7, 7],
    conditioned_on: 'text query',
  },
}

beforeEach(() => {
  vi.clearAllMocks()
  getHeatmap.mockResolvedValue({ heatmap_base64: FAKE_B64, image_id: 'img7' })
})

describe('ImagePreviewModal request shape', () => {
  it('asks for the clicked image conditioned on the exact query', async () => {
    renderModal(TARGET, STATS)

    await waitFor(() => expect(getHeatmap).toHaveBeenCalled())
    expect(getHeatmap).toHaveBeenCalledWith('img7', 'a dog on a couch')
  })

  it('does not request a heatmap when there is no text query', async () => {
    // Uploads, URL searches and similar searches all come in with query: null.
    // Asking for a heatmap anyway would draw one based on nothing.
    renderModal({ ...TARGET, query: null }, STATS)

    await screen.findByText(/not available/i)
    expect(getHeatmap).not.toHaveBeenCalled()
  })

  it('refetches when the query changes for the same image', async () => {
    const { rerender } = renderModal(TARGET, STATS)
    await waitFor(() => expect(getHeatmap).toHaveBeenCalledTimes(1))

    const client = new QueryClient({ defaultOptions: { queries: { retry: false } } })
    rerender(
      <QueryClientProvider client={client}>
        <ImagePreviewModal target={{ ...TARGET, query: 'a red bus' }} stats={STATS} onClose={() => {}} />
      </QueryClientProvider>
    )

    // The query is part of the cache key because the same image gives a different
    // map for a different query, which is what makes the feature work at all.
    await waitFor(() => expect(getHeatmap).toHaveBeenCalledWith('img7', 'a red bus'))
  })
})

describe('ImagePreviewModal method caption', () => {
  it('states the method from the API rather than a hardcoded number', async () => {
    renderModal(TARGET, STATS)

    const caption = await screen.findByTestId('heatmap-method')
    expect(caption).toHaveTextContent('Grad-CAM')
    expect(caption).toHaveTextContent('75%')
    expect(caption).toHaveTextContent('7×7')
  })

  it('follows the API when the depth changes', async () => {
    // These come from the API so that changing GRADCAM_DEPTH does not leave the UI
    // showing the old number.
    renderModal(TARGET, {
      ...STATS,
      heatmap: { ...STATS.heatmap, depth_fraction: 0.5, patch_grid: [14, 14] },
    })

    const caption = await screen.findByTestId('heatmap-method')
    expect(caption).toHaveTextContent('50%')
    expect(caption).toHaveTextContent('14×14')
  })

  it('still renders the overlay when stats have not loaded yet', async () => {
    renderModal(TARGET, undefined)

    const caption = await screen.findByTestId('heatmap-method')
    expect(caption).toHaveTextContent(/warmer colours/i)
    expect(caption).not.toHaveTextContent('Grad-CAM')
  })
})

describe('ImagePreviewModal failure', () => {
  it('says the heatmap failed rather than showing a blank panel', async () => {
    getHeatmap.mockRejectedValue(new Error('boom'))

    renderModal(TARGET, STATS)

    expect(await screen.findByText(/could not generate heatmap/i)).toBeInTheDocument()
  })
})

describe('ImagePreviewModal details panel', () => {
  const DETAILED = {
    ...TARGET,
    imageId: '000000391895',
    filename: '000000391895.jpg',
    rank: 3,
    total: 24,
    retrievalScore: 0.3142,
    rerankScore: 0.3142,
  }

  it('shows where this result sat in the ranking', async () => {
    renderModal(DETAILED, STATS)
    expect(await screen.findByText(/#3 of 24/)).toBeInTheDocument()
  })

  it('shows the image id and both stage scores', async () => {
    renderModal(DETAILED, STATS)

    expect(await screen.findByText('000000391895')).toBeInTheDocument()
    // Both stages are shown even when equal. Hiding the second would conceal
    // the project's own finding: stage 2 almost never changes anything.
    const scores = screen.getAllByText('0.3142')
    expect(scores).toHaveLength(2)
  })

  it('says outright when stage 2 left the score untouched', async () => {
    renderModal(DETAILED, STATS)
    expect(await screen.findByTestId('stage2-unchanged')).toBeInTheDocument()
  })

  it('does not claim stage 2 was inert when it actually moved the score', async () => {
    renderModal({ ...DETAILED, rerankScore: 0.4010 }, STATS)

    await screen.findByText('0.4010')
    expect(screen.queryByTestId('stage2-unchanged')).not.toBeInTheDocument()
  })

  it('offers a similar search from the preview', async () => {
    const onSimilarSearch = vi.fn()
    const client = new QueryClient({ defaultOptions: { queries: { retry: false } } })
    render(
      <QueryClientProvider client={client}>
        <ImagePreviewModal
          target={DETAILED}
          stats={STATS}
          onSimilarSearch={onSimilarSearch}
          onClose={() => {}}
        />
      </QueryClientProvider>
    )

    await userEvent.click(await screen.findByRole('button', { name: /find similar/i }))
    expect(onSimilarSearch).toHaveBeenCalledWith('000000391895')
  })
})

// The map does not always point at something. A query matching no part of an
// image produces a saliency map with nothing positive in it, and min-max
// normalising that used to paint the least-negative patch red and return a
// confident, inverted overlay. The response now carries the decision.

describe('the heatmap says when it localised nothing', () => {
  it('shows the reason instead of explaining an overlay that is not there', async () => {
    getHeatmap.mockResolvedValue({
      heatmap_base64: FAKE_B64,
      localised: false,
      reason: 'This query does not localise in this image.',
    })

    renderModal(TARGET, STATS)

    await waitFor(() => expect(screen.getByTestId('heatmap-not-localised')).toBeTruthy())
    expect(screen.getByTestId('heatmap-not-localised').textContent).toContain(
      'does not localise'
    )
  })

  it('explains the overlay normally when it did localise', async () => {
    getHeatmap.mockResolvedValue({ heatmap_base64: FAKE_B64, localised: true, reason: null })

    renderModal(TARGET, STATS)

    await waitFor(() => expect(screen.getByTestId('heatmap-method')).toBeTruthy())
    expect(screen.queryByTestId('heatmap-not-localised')).toBeNull()
    expect(screen.getByTestId('heatmap-method').textContent).toContain('Warmer colours')
  })

  it('quotes every localisation figure with its control', async () => {
    // 17.5% on small objects is eleven times chance and 80.5% on large ones is
    // 1.6 times chance. Shown apart, the ordering reads backwards.
    getHeatmap.mockResolvedValue({ heatmap_base64: FAKE_B64, localised: true, reason: null })

    renderModal(TARGET, {
      ...STATS,
      heatmap: {
        ...STATS.heatmap,
        localisation: {
          strata: {
            small: { n: 200, hit_rate: 0.175, control: 0.015 },
            large: { n: 200, hit_rate: 0.805, control: 0.5038 },
          },
        },
      },
    })

    await waitFor(() => expect(screen.getByTestId('heatmap-localisation')).toBeTruthy())
    const text = screen.getByTestId('heatmap-localisation').textContent
    expect(text).toContain('small 18% vs 1.5% chance')
    expect(text).toContain('large 81% vs 50.4% chance')
  })

  it('shows no localisation line when the measurement was not shipped', async () => {
    getHeatmap.mockResolvedValue({ heatmap_base64: FAKE_B64, localised: true, reason: null })

    renderModal(TARGET, STATS)

    await waitFor(() => expect(screen.getByTestId('heatmap-method')).toBeTruthy())
    expect(screen.queryByTestId('heatmap-localisation')).toBeNull()
  })
})
