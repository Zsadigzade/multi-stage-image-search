import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

// Counts every model the page asks transformers.js for. Nothing is downloaded: the
// library is replaced, and so is fetch.
const loaded = vi.hoisted(() => ({ text: 0, tokenizer: 0, image: 0 }))

vi.mock('@huggingface/transformers', () => ({
  AutoTokenizer: {
    from_pretrained: async () => {
      loaded.tokenizer += 1
      return () => ({})
    },
  },
  CLIPTextModelWithProjection: {
    from_pretrained: async () => {
      loaded.text += 1
      return async () => ({ text_embeds: { data: Float32Array.from([1, 0]) } })
    },
  },
  AutoModel: {
    from_pretrained: async () => {
      loaded.image += 1
      return async () => ({ last_hidden_state: { dims: [1, 2, 2], data: Float32Array.from([1, 0, 0, 1]) } })
    },
  },
  Tensor: class {
    constructor(type, data, dims) {
      Object.assign(this, { type, data, dims })
    }
  },
}))

const MODEL_URL = 'https://huggingface.co/Xenova/dinov2-base/resolve/main/onnx/model_fp16.onnx'

function manifest(imageEncoder = { repo: 'Xenova/dinov2-base', dtype: 'fp16', heatmap: true }) {
  return {
    ids: ['a', 'b'],
    filenames: ['a.jpg', 'b.jpg'],
    dim: 2,
    image_dim: 2,
    text_encoder: { repo: 'Xenova/clip-vit-base-patch32', dtype: 'fp16' },
    image_encoder: imageEncoder,
    stats: { indexed_images: 2 },
  }
}

let requests
let site

function serve(url, init = {}) {
  const method = init.method ?? 'GET'
  requests.push(`${method} ${url}`)
  if (url === '/index/manifest.json') return new Response(JSON.stringify(site))
  if (url.endsWith('.f32')) return new Response(Float32Array.from([1, 0, 0, 1]).buffer)
  if (url === MODEL_URL && method === 'HEAD') {
    return new Response(null, { headers: { 'content-length': '173475319' } })
  }
  return new Response(null, { status: 404 })
}

function cacheHolding(urls) {
  return {
    open: async () => ({ match: async (url) => (urls.includes(url) ? new Response('x') : undefined) }),
  }
}

async function settle() {
  await new Promise((resolve) => setTimeout(resolve, 20))
}

beforeEach(() => {
  vi.resetModules()
  Object.assign(loaded, { text: 0, tokenizer: 0, image: 0 })
  requests = []
  site = manifest()
  vi.stubGlobal('fetch', vi.fn(async (url, init) => serve(url, init)))
  vi.stubGlobal('caches', cacheHolding([]))
})

afterEach(() => {
  vi.unstubAllGlobals()
  vi.restoreAllMocks()
})

describe('what opening the static demo downloads', () => {
  it('downloads no model and no vectors until something is searched', async () => {
    const pages = await import('./pagesApi')

    await pages.getStats()
    await pages.getHealth()
    await settle()

    expect(loaded).toEqual({ text: 0, tokenizer: 0, image: 0 })
    expect(requests).toEqual(['GET /index/manifest.json'])
  })

  it('downloads the text model and the text vectors on the first search, and nothing else', async () => {
    const pages = await import('./pagesApi')

    const body = await pages.retrieveText('a dog', 1, 2)

    expect(body.results).toHaveLength(1)
    expect(loaded).toEqual({ text: 1, tokenizer: 1, image: 0 })
    expect(requests.filter((r) => r.endsWith('.f32'))).toEqual(['GET /index/clip.f32'])
  })
})

describe('asking before a heatmap downloads the image model', () => {
  it('needs no download for a text-query map', async () => {
    const pages = await import('./pagesApi')

    expect(await pages.heatmapDownload(null)).toBeNull()
  })

  it('names the model and its size, and does not start the download', async () => {
    const pages = await import('./pagesApi')

    expect(await pages.heatmapDownload('browser-1')).toEqual({
      label: 'image retrieval model',
      bytes: 173475319,
    })
    expect(loaded.image).toBe(0)
  })

  it('does not ask when the browser kept the model from an earlier visit', async () => {
    vi.stubGlobal('caches', cacheHolding([MODEL_URL]))
    const pages = await import('./pagesApi')

    expect(await pages.heatmapDownload('browser-1')).toBeNull()
  })

  it('does not ask once an upload on this page has loaded the model', async () => {
    vi.stubGlobal('createImageBitmap', async () => ({ width: 2, height: 2, close() {} }))
    vi.spyOn(HTMLCanvasElement.prototype, 'getContext').mockReturnValue({
      drawImage() {},
      getImageData: (x, y, w, h) => ({ data: new Uint8ClampedArray(w * h * 4) }),
    })
    const pages = await import('./pagesApi')

    await pages.retrieveImage(new Blob(['x']), 1, 2)

    expect(loaded.image).toBe(1)
    expect(await pages.heatmapDownload('browser-1')).toBeNull()
  })

  it('still asks, without a size, when the size cannot be read', async () => {
    vi.stubGlobal(
      'fetch',
      vi.fn(async (url, init) => {
        if (init?.method === 'HEAD') throw new TypeError('Failed to fetch')
        return serve(url, init)
      }),
    )
    const pages = await import('./pagesApi')

    expect(await pages.heatmapDownload('browser-1')).toEqual({
      label: 'image retrieval model',
      bytes: null,
    })
  })

  it('does not ask for a map the site refuses to draw anyway', async () => {
    site = manifest({ repo: 'Xenova/dinov2-base', dtype: 'fp16', heatmap: false })
    const pages = await import('./pagesApi')

    expect(await pages.heatmapDownload('browser-1')).toBeNull()
  })
})
