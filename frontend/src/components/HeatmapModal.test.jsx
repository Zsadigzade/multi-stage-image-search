import { describe, it, expect, vi, beforeEach } from 'vitest'
import { render, screen, waitFor } from '@testing-library/react'
import { QueryClient, QueryClientProvider } from '@tanstack/react-query'

import HeatmapModal from './HeatmapModal'
import { getHeatmap } from '../services/api'

vi.mock('../services/api', () => ({ getHeatmap: vi.fn() }))

// A 1x1 JPEG is enough: nothing here inspects the pixels.
const FAKE_B64 = '/9j/4AAQSkZJRg=='

function renderModal(target, stats) {
  const client = new QueryClient({
    defaultOptions: { queries: { retry: false } },
  })
  return render(
    <QueryClientProvider client={client}>
      <HeatmapModal target={target} stats={stats} onClose={() => {}} />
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

describe('HeatmapModal request shape', () => {
  it('asks for the clicked image conditioned on the exact query', async () => {
    renderModal(TARGET, STATS)

    await waitFor(() => expect(getHeatmap).toHaveBeenCalled())
    expect(getHeatmap).toHaveBeenCalledWith('img7', 'a dog on a couch')
  })

  it('does not request a heatmap when there is no text query', async () => {
    // Uploads, URL queries and similar-searches all arrive with query: null.
    // Requesting one anyway would produce an overlay conditioned on nothing.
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
        <HeatmapModal target={{ ...TARGET, query: 'a red bus' }} stats={STATS} onClose={() => {}} />
      </QueryClientProvider>
    )

    // The query is part of the cache key precisely because the same image
    // produces a different map for a different query — which is the property
    // that proves the feature is query-conditional at all.
    await waitFor(() => expect(getHeatmap).toHaveBeenCalledWith('img7', 'a red bus'))
  })
})

describe('HeatmapModal method caption', () => {
  it('states the method from the API rather than a hardcoded number', async () => {
    renderModal(TARGET, STATS)

    const caption = await screen.findByTestId('heatmap-method')
    expect(caption).toHaveTextContent('Grad-CAM')
    expect(caption).toHaveTextContent('75%')
    expect(caption).toHaveTextContent('7×7')
  })

  it('follows the API when the depth changes', async () => {
    // The point of serving these: retuning GRADCAM_DEPTH must not leave the UI
    // asserting the old figure.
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

describe('HeatmapModal failure', () => {
  it('says the heatmap failed rather than showing a blank panel', async () => {
    getHeatmap.mockRejectedValue(new Error('boom'))

    renderModal(TARGET, STATS)

    expect(await screen.findByText(/could not generate heatmap/i)).toBeInTheDocument()
  })
})
