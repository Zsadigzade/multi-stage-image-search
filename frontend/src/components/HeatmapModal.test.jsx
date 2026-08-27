import { describe, it, expect, vi, beforeEach } from 'vitest'
import { render, screen, waitFor } from '@testing-library/react'
import { QueryClient, QueryClientProvider } from '@tanstack/react-query'

import HeatmapModal from './HeatmapModal'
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
        <HeatmapModal target={{ ...TARGET, query: 'a red bus' }} stats={STATS} onClose={() => {}} />
      </QueryClientProvider>
    )

    // The query is part of the cache key because the same image gives a different
    // map for a different query, which is what makes the feature work at all.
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

describe('HeatmapModal failure', () => {
  it('says the heatmap failed rather than showing a blank panel', async () => {
    getHeatmap.mockRejectedValue(new Error('boom'))

    renderModal(TARGET, STATS)

    expect(await screen.findByText(/could not generate heatmap/i)).toBeInTheDocument()
  })
})
