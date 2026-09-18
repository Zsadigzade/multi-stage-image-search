import { describe, it, expect, vi, beforeEach } from 'vitest'
import { render, screen, waitFor } from '@testing-library/react'
import userEvent from '@testing-library/user-event'
import { QueryClient, QueryClientProvider } from '@tanstack/react-query'

import ImagePreviewModal from './ImagePreviewModal'
import { getHeatmap, heatmapDownload } from '../services/api'

vi.mock('../services/api', () => ({ getHeatmap: vi.fn(), heatmapDownload: vi.fn() }))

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

const TEXT_MAP = {
  model: 'ViT-B/32',
  method: 'Grad-CAM',
  depth_fraction: 0.75,
  patch_grid: [7, 7],
  conditioned_on: 'text query',
}

const IMAGE_MAP = {
  model: 'facebook/dinov2-base',
  method: 'patch similarity',
  patch_grid: [16, 16],
  conditioned_on: 'query image',
  localisation: null,
}

const STATS = {
  retrieval_model: 'ViT-B/32',
  heatmap: { text: TEXT_MAP, image: IMAGE_MAP },
}

beforeEach(() => {
  vi.clearAllMocks()
  heatmapDownload.mockResolvedValue(null)
  getHeatmap.mockResolvedValue({
    heatmap_base64: FAKE_B64,
    image_id: 'img7',
    method: 'clip-query-conditional',
    model: 'ViT-B/32',
  })
})

describe('ImagePreviewModal request shape', () => {
  it('asks for the clicked image conditioned on the exact query', async () => {
    renderModal(TARGET, STATS)

    await waitFor(() => expect(getHeatmap).toHaveBeenCalled())
    expect(getHeatmap).toHaveBeenCalledWith('img7', 'a dog on a couch', undefined)
  })

  it('does not request a heatmap when there is nothing to explain against', async () => {
    renderModal({ ...TARGET, query: null, queryRef: null }, STATS)

    await screen.findByText(/no query to explain/i)
    expect(getHeatmap).not.toHaveBeenCalled()
  })

  it('sends the query ref of an image search so the map comes from that space', async () => {
    renderModal({ ...TARGET, query: null, queryRef: 'ref00001' }, STATS)

    await waitFor(() => expect(getHeatmap).toHaveBeenCalled())
    expect(getHeatmap).toHaveBeenCalledWith('img7', '', 'ref00001')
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

    await waitFor(() =>
      expect(getHeatmap).toHaveBeenCalledWith('img7', 'a red bus', undefined)
    )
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
    renderModal(TARGET, {
      ...STATS,
      heatmap: {
        ...STATS.heatmap,
        text: { ...TEXT_MAP, depth_fraction: 0.5, patch_grid: [14, 14] },
      },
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

// In the static demo an image-query map runs DINOv2 in the browser. After a similar
// search nothing else has needed that model, and opening a preview used to start a
// 174 MB download nobody asked for.
describe('a heatmap that needs a model download waits to be asked', () => {
  const IMAGE_TARGET = { ...TARGET, query: null, queryRef: 'ref00001' }

  it('shows the photo and the download size instead of starting the download', async () => {
    heatmapDownload.mockResolvedValue({ label: 'image retrieval model', bytes: 173475319 })

    renderModal(IMAGE_TARGET, STATS)

    expect(await screen.findByRole('button', { name: /show heatmap/i })).toBeInTheDocument()
    expect(screen.getByText(/image retrieval model/i)).toHaveTextContent('173 MB')
    expect(getHeatmap).not.toHaveBeenCalled()
  })

  it('draws the map once the visitor asks for it', async () => {
    heatmapDownload.mockResolvedValue({ label: 'image retrieval model', bytes: 173475319 })
    renderModal(IMAGE_TARGET, STATS)

    await userEvent.click(await screen.findByRole('button', { name: /show heatmap/i }))

    await waitFor(() => expect(getHeatmap).toHaveBeenCalledWith('img7', '', 'ref00001'))
    expect(screen.queryByRole('button', { name: /show heatmap/i })).not.toBeInTheDocument()
  })

  it('says a download is needed even when its size is unknown', async () => {
    heatmapDownload.mockResolvedValue({ label: 'image retrieval model', bytes: null })

    renderModal(IMAGE_TARGET, STATS)

    await screen.findByRole('button', { name: /show heatmap/i })
    const note = screen.getByText(/image retrieval model/i)
    expect(note).toHaveTextContent(/one-time download/i)
    expect(note).not.toHaveTextContent('MB')
  })

  it('draws at once when the map needs no download', async () => {
    renderModal(IMAGE_TARGET, STATS)

    await waitFor(() => expect(getHeatmap).toHaveBeenCalledWith('img7', '', 'ref00001'))
    expect(screen.queryByRole('button', { name: /show heatmap/i })).not.toBeInTheDocument()
  })
})

describe('ImagePreviewModal failure', () => {
  it('says the heatmap failed rather than showing a blank panel', async () => {
    getHeatmap.mockRejectedValue(new Error('boom'))

    renderModal(TARGET, STATS)

    // No status is a network failure, which the modal retries once after the default
    // one-second delay before it reports anything.
    expect(await screen.findByText(/could not generate heatmap/i, {}, { timeout: 4000 })).toBeInTheDocument()
  })

  // The API states why: a query image no longer held, a map the static demo does not
  // draw, an image the site has no map for. The panel used to drop all of that.
  it('shows the reason the API gave for the failure', async () => {
    const error = new Error('gone')
    error.response = {
      status: 410,
      data: { detail: 'The query image behind this map is no longer held. Search again.' },
    }
    getHeatmap.mockRejectedValue(error)

    renderModal(TARGET, STATS)

    expect(await screen.findByText(/no longer held\. search again/i)).toBeInTheDocument()
  })

  it('asks once for a heatmap the API refused, even where the client retries by default', async () => {
    const refused = Object.assign(new Error('gone'), { response: { status: 410, data: {} } })
    getHeatmap.mockRejectedValue(refused)
    const client = new QueryClient({ defaultOptions: { queries: { retry: 1, retryDelay: 0 } } })

    render(
      <QueryClientProvider client={client}>
        <ImagePreviewModal target={TARGET} stats={STATS} onClose={() => {}} />
      </QueryClientProvider>
    )

    expect(await screen.findByText(/could not generate heatmap/i)).toBeInTheDocument()
    expect(getHeatmap).toHaveBeenCalledTimes(1)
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
    getHeatmap.mockResolvedValue({
      heatmap_base64: FAKE_B64,
      localised: true,
      reason: null,
      method: 'clip-query-conditional',
      model: 'ViT-B/32',
    })

    renderModal(TARGET, STATS)

    await waitFor(() => expect(screen.getByTestId('heatmap-method')).toBeTruthy())
    expect(screen.queryByTestId('heatmap-not-localised')).toBeNull()
    expect(screen.getByTestId('heatmap-method').textContent).toContain('Warmer colours')
  })

  it('quotes every localisation figure with its control', async () => {
    getHeatmap.mockResolvedValue({
      heatmap_base64: FAKE_B64,
      localised: true,
      reason: null,
      method: 'clip-query-conditional',
      model: 'ViT-B/32',
    })

    renderModal(TARGET, {
      ...STATS,
      heatmap: {
        ...STATS.heatmap,
        text: {
          ...TEXT_MAP,
          localisation: {
            strata: {
              small: { n: 200, hit_rate: 0.175, control: 0.015 },
              large: { n: 200, hit_rate: 0.805, control: 0.5038 },
            },
          },
        },
      },
    })

    await waitFor(() => expect(screen.getByTestId('heatmap-localisation')).toBeTruthy())
    const text = screen.getByTestId('heatmap-localisation').textContent
    expect(text).toContain('small 18% against 1.5% by chance')
    expect(text).toContain('large 81% against 50.4% by chance')
    // Counted from the payload. This line hardcoded 1200 while the figures
    // beside it come from the reporting half of the run.
    expect(text).toContain('Measured over 400 COCO objects')
    expect(text).not.toContain('1200')
  })

  it('says a map is unmeasured rather than quoting nothing at all', async () => {
    getHeatmap.mockResolvedValue({
      heatmap_base64: FAKE_B64,
      localised: true,
      reason: null,
      method: 'clip-query-conditional',
      model: 'ViT-B/32',
    })

    renderModal(TARGET, STATS)

    await waitFor(() => expect(screen.getByTestId('heatmap-method')).toBeTruthy())
    expect(screen.queryByTestId('heatmap-localisation')).toBeNull()
    expect(screen.getByTestId('heatmap-unmeasured').textContent).toContain('no measured')
  })

  it('describes the dinov2 map as conditioned on the query image, not on text', async () => {
    getHeatmap.mockResolvedValue({
      heatmap_base64: FAKE_B64,
      localised: true,
      reason: null,
      method: 'dinov2-patch-similarity',
      model: 'facebook/dinov2-base',
    })

    renderModal({ ...TARGET, query: null, queryRef: 'ref00001' }, STATS)

    const caption = await screen.findByTestId('heatmap-method')
    expect(caption.textContent).toContain('query image')
    expect(caption.textContent).not.toContain('query text')
    expect(caption).toHaveTextContent('16×16')
    expect(caption).toHaveTextContent('facebook/dinov2-base')
  })

  it('never quotes the text map figures for a map dinov2 drew', async () => {
    getHeatmap.mockResolvedValue({
      heatmap_base64: FAKE_B64,
      localised: true,
      reason: null,
      method: 'dinov2-patch-similarity',
      model: 'facebook/dinov2-base',
    })

    renderModal({ ...TARGET, query: null, queryRef: 'ref00001' }, {
      ...STATS,
      heatmap: {
        ...STATS.heatmap,
        text: {
          ...TEXT_MAP,
          localisation: { strata: { small: { n: 200, hit_rate: 0.175, control: 0.015 } } },
        },
      },
    })

    await waitFor(() => expect(screen.getByTestId('heatmap-method')).toBeTruthy())
    expect(screen.queryByTestId('heatmap-localisation')).toBeNull()
    expect(screen.getByTestId('heatmap-unmeasured')).toBeTruthy()
  })

  it('quotes the dinov2 figures, with controls, for a map dinov2 drew', async () => {
    getHeatmap.mockResolvedValue({
      heatmap_base64: FAKE_B64,
      localised: true,
      reason: null,
      method: 'dinov2-patch-similarity',
      model: 'facebook/dinov2-base',
    })

    renderModal({ ...TARGET, query: null, queryRef: 'ref00001' }, {
      ...STATS,
      heatmap: {
        text: {
          ...TEXT_MAP,
          localisation: { strata: { small: { n: 200, hit_rate: 0.175, control: 0.015 } } },
        },
        image: {
          ...IMAGE_MAP,
          localisation: { strata: { small: { n: 200, hit_rate: 0.25, control: 0.01498 } } },
        },
      },
    })

    await waitFor(() => expect(screen.getByTestId('heatmap-localisation')).toBeTruthy())
    const text = screen.getByTestId('heatmap-localisation').textContent
    expect(text).toContain('small 25% against 1.5% by chance')
    expect(text).not.toContain('18%')
  })
  it('does not lend the query-conditional hit rates to an unconditional map', async () => {
    // The fallback map is measured at 51.0% against a 50.4% random-patch control on
    // large objects. entryFor sent every non-DINOv2 method to the text entry, so the
    // interface printed 'gradient x activation' and 17.5/59.0/80.5 beside it.
    getHeatmap.mockResolvedValue({
      heatmap_base64: FAKE_B64,
      localised: true,
      method: 'clip-unconditional',
      model: 'ViT-B/32',
    })

    renderModal(TARGET, {
      ...STATS,
      heatmap: {
        ...STATS.heatmap,
        unconditional: {
          model: 'ViT-B/32',
          method: 'attention rollout',
          patch_grid: [7, 7],
          conditioned_on: null,
          localisation: null,
        },
      },
    })

    await waitFor(() => expect(screen.getByTestId('heatmap-method')).toBeTruthy())
    const panel = screen.getByTestId('heatmap-method').textContent

    expect(panel).toContain('not conditioned on your query')
    expect(panel).toContain('attention rollout')
    expect(panel).not.toContain('gradient x activation')
    expect(screen.queryByTestId('heatmap-localisation')).toBeNull()
    expect(screen.getByTestId('heatmap-unmeasured')).toBeTruthy()
  })
})
