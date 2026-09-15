import { describe, expect, it } from 'vitest'
import { createBrowserApi } from './browserApi'

const unit = (v) => {
  const n = Math.hypot(...v)
  return v.map((x) => x / n)
}

function fixture() {
  const rows = [
    ['a', [1, 0, 0]],
    ['b', [0.8, 0.6, 0]],
    ['c', [0, 1, 0]],
    ['d', [0, 0, 1]],
    ['e', [-1, 0, 0]],
  ]
  const vectors = new Float32Array(rows.flatMap(([, v]) => unit(v)))
  return {
    ids: rows.map(([id]) => id),
    filenames: rows.map(([id]) => `${id}.jpg`),
    dim: 3,
    vectors,
    stats: { indexed_images: rows.length, rerank_model: null, retrieval_model: 'ViT-B/32' },
  }
}

function api(overrides = {}) {
  return createBrowserApi({
    loadIndex: async () => fixture(),
    encodeText: async () => Float32Array.from(unit([1, 0.1, 0])),
    baseUrl: '/demo/',
    defaultTopK: 3,
    defaultPool: 4,
    ...overrides,
  })
}

async function rejection(promise) {
  try {
    await promise
  } catch (error) {
    return error
  }
  throw new Error('expected a rejection')
}

describe('browser text search', () => {
  it('ranks every indexed image by cosine, best first', async () => {
    const body = await api().searchText('anything', 4, 5)

    expect(body.results.map((r) => r.image_id)).toEqual(['a', 'b', 'c', 'd'])
    const scores = body.results.map((r) => r.rerank_score)
    expect(scores).toEqual([...scores].sort((x, y) => y - x))
  })

  it('returns the fields the backend returns, so the UI cannot tell them apart', async () => {
    const body = await api().searchText('a dog', 2)

    expect(Object.keys(body).sort()).toEqual(
      ['query', 'query_ref', 'rerank_ms', 'results', 'retrieval_ms', 'total_candidates', 'total_ms'].sort(),
    )
    expect(Object.keys(body.results[0]).sort()).toEqual(
      ['filename', 'full_url', 'image_id', 'rerank_score', 'retrieval_score', 'thumbnail_url'].sort(),
    )
    expect(body.query).toBe('a dog')
    expect(body.query_ref).toBeNull()
  })

  it('rounds timings to one decimal, as the backend does', async () => {
    const body = await api().searchText('q', 1)

    for (const key of ['retrieval_ms', 'rerank_ms', 'total_ms']) {
      expect(body[key]).toBe(Math.round(body[key] * 10) / 10)
    }
  })

  it('reports one score twice, because there is no second stage to differ', async () => {
    const [top] = (await api().searchText('q', 1)).results

    expect(top.retrieval_score).toBe(top.rerank_score)
  })

  it('serves images from the site, under its base path', async () => {
    const [top] = (await api().searchText('q', 1)).results

    expect(top.thumbnail_url).toBe('/demo/thumbnails/a.jpg')
    expect(top.full_url).toBe('/demo/thumbnails/a.jpg')
  })

  it('uses the server defaults for top_k and pool when none are given', async () => {
    const body = await api().searchText('q')

    expect(body.results).toHaveLength(3)
    expect(body.total_candidates).toBe(4)
  })

  it('refuses a top_k above the pool with the status the backend uses', async () => {
    const error = await rejection(api().searchText('q', 5, 4))

    expect(error.response.status).toBe(422)
    expect(error.response.data.detail).toMatch(/top_k=5 exceeds the 4 candidates/)
  })

  it('never returns more images than are indexed', async () => {
    const body = await api().searchText('q', 5, 200)

    expect(body.results).toHaveLength(5)
    expect(body.total_candidates).toBe(5)
  })

  it('reports a model that failed to load as unavailable, not as an unreachable server', async () => {
    const error = await rejection(
      api({
        encodeText: async () => {
          throw new Error("Can't create a session")
        },
      }).searchText('q'),
    )

    expect(error.response.status).toBe(503)
    expect(error.response.data.detail).toMatch(/in-browser model.*Can't create a session/)
  })

  it('reports an index that failed to download the same way', async () => {
    const error = await rejection(
      api({
        loadIndex: async () => {
          throw new Error('index/clip.f32: HTTP 404')
        },
      }).searchText('q'),
    )

    expect(error.response.status).toBe(503)
    expect(error.response.data.detail).toMatch(/HTTP 404/)
  })

  it('loads the index once however many searches run', async () => {
    let loads = 0
    const counted = api({
      loadIndex: async () => {
        loads += 1
        return fixture()
      },
    })

    await Promise.all([counted.searchText('x'), counted.searchText('y')])
    await counted.getStats()

    expect(loads).toBe(1)
  })
})

function picture(width = 32, height = 24) {
  const data = new Uint8ClampedArray(width * height * 3)
  for (let i = 0; i < data.length; i += 1) data[i] = (i * 37) % 256
  return { width, height, data }
}

// A basis whose map, for the unit text vector the fixture encoder returns, is `cam`.
function basisFor(cam) {
  const text = unit([1, 0.1, 0])
  const basis = new Float32Array(49 * 3)
  cam.forEach((value, patch) => {
    basis[patch * 3] = value / text[0]
  })
  return basis
}

function heatmapApi({ cam, ...overrides }) {
  const encoded = []
  const instance = api({
    loadSaliencyBasis: async () => basisFor(cam),
    loadPixels: async () => picture(),
    encodeJpeg: async (image) => {
      encoded.push(image)
      return `jpeg:${image.width}x${image.height}`
    },
    ...overrides,
  })
  return { instance, encoded }
}

describe('browser text heatmap', () => {
  const peaked = Array.from({ length: 49 }, (_, i) => (i === 24 ? 1 : i === 25 ? 0.6 : 0.01))

  it('draws the query-conditional map and names it the way the backend does', async () => {
    const { instance, encoded } = heatmapApi({ cam: peaked })

    const body = await instance.getHeatmap('a', 'a bus')

    expect(body).toMatchObject({
      image_id: 'a',
      heatmap_base64: 'jpeg:32x24',
      localised: true,
      reason: null,
      method: 'clip-query-conditional',
      model: 'ViT-B/32',
    })
    expect(Array.from(encoded[0].data)).not.toEqual(Array.from(picture().data))
  })

  it('shows the plain picture and says why when the query localises nowhere', async () => {
    const { instance, encoded } = heatmapApi({ cam: new Array(49).fill(0.2) })

    const body = await instance.getHeatmap('a', 'a bus')

    expect(body.localised).toBe(false)
    expect(body.reason).toMatch(/does not localise in this image/)
    expect(Array.from(encoded[0].data)).toEqual(Array.from(picture().data))
  })

  it('encodes the query once for the search and its heatmaps', async () => {
    let encodings = 0
    const { instance } = heatmapApi({
      cam: peaked,
      encodeText: async () => {
        encodings += 1
        return Float32Array.from(unit([1, 0.1, 0]))
      },
    })

    await instance.searchText('a bus', 2)
    await instance.getHeatmap('a', 'a bus')
    await instance.getHeatmap('b', 'a bus')

    expect(encodings).toBe(1)
  })

  it('answers 404 for an image the site has no map for', async () => {
    const missing = new Error('maps/clip/zzz.f16: HTTP 404')
    missing.status = 404
    const { instance } = heatmapApi({
      cam: peaked,
      loadSaliencyBasis: async () => {
        throw missing
      },
    })

    const error = await rejection(instance.getHeatmap('zzz', 'a bus'))

    expect(error.response.status).toBe(404)
  })

  it('refuses a request with no query and no query image, which needs the unmeasured rollout', async () => {
    const { instance } = heatmapApi({ cam: peaked })

    const error = await rejection(instance.getHeatmap('a', ''))

    expect(error.response.status).toBe(501)
  })
})

describe('what the browser demo does not do yet', () => {
  it.each([
    ['searchImage', [new Blob()]],
    ['searchImageUrl', ['https://example.com/x.jpg']],
    ['searchSimilar', ['a']],
  ])('%s answers 501 with a reason instead of failing silently', async (name, args) => {
    const error = await rejection(api()[name](...args))

    expect(error.response.status).toBe(501)
    expect(error.response.data.detail).toMatch(/RUN_ME\.bat/)
  })
})

describe('stats and health', () => {
  it('reports the exported stats, with no reranker loaded', async () => {
    const stats = await api().getStats()

    expect(stats.rerank_model).toBeNull()
    expect(stats.indexed_images).toBe(5)
  })

  it('reports health from the index it actually loaded', async () => {
    expect(await api().getHealth()).toMatchObject({ indexed_images: 5 })
  })
})
