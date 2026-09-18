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

function manifestOf({ ids, filenames, dim, stats }) {
  return { ids, filenames, dim, stats }
}

function api(overrides = {}) {
  return createBrowserApi({
    loadManifest: async () => manifestOf(fixture()),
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
    const body = await api().retrieveText('anything', 4, 5)

    expect(body.results.map((r) => r.image_id)).toEqual(['a', 'b', 'c', 'd'])
    const scores = body.results.map((r) => r.rerank_score)
    expect(scores).toEqual([...scores].sort((x, y) => y - x))
  })

  it('returns the fields the backend returns, so the UI cannot tell them apart', async () => {
    const body = await api().retrieveText('a dog', 2)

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
    const body = await api().retrieveText('q', 1)

    for (const key of ['retrieval_ms', 'rerank_ms', 'total_ms']) {
      expect(body[key]).toBe(Math.round(body[key] * 10) / 10)
    }
  })

  it('reports one score twice, because there is no second stage to differ', async () => {
    const [top] = (await api().retrieveText('q', 1)).results

    expect(top.retrieval_score).toBe(top.rerank_score)
  })

  it('serves images from the site, under its base path', async () => {
    const [top] = (await api().retrieveText('q', 1)).results

    expect(top.thumbnail_url).toBe('/demo/thumbnails/a.jpg')
    expect(top.full_url).toBe('/demo/thumbnails/a.jpg')
  })

  it('uses the server defaults for top_k and pool when none are given', async () => {
    const body = await api().retrieveText('q')

    expect(body.results).toHaveLength(3)
    expect(body.total_candidates).toBe(4)
  })

  it('refuses a top_k above the pool with the status the backend uses', async () => {
    const error = await rejection(api().retrieveText('q', 5, 4))

    expect(error.response.status).toBe(422)
    expect(error.response.data.detail).toMatch(/top_k=5 exceeds the 4 candidates/)
  })

  it('never returns more images than are indexed', async () => {
    const body = await api().retrieveText('q', 5, 200)

    expect(body.results).toHaveLength(5)
    expect(body.total_candidates).toBe(5)
  })

  it('reports a model that failed to load as unavailable, not as an unreachable server', async () => {
    const error = await rejection(
      api({
        encodeText: async () => {
          throw new Error("Can't create a session")
        },
      }).retrieveText('q'),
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
      }).retrieveText('q'),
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

    await Promise.all([counted.retrieveText('x'), counted.retrieveText('y')])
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

    await instance.retrieveText('a bus', 2)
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

function imageFixture() {
  const rows = { a: [1, 0], b: [0.8, 0.6], c: [0.6, 0.8], d: [0, 1], e: [-1, 0] }
  return {
    imageDim: 2,
    imageVectors: new Float32Array(fixture().ids.flatMap((id) => rows[id])),
  }
}

// Patch tokens whose similarity to the reference [1, 0] peaks at patch 100.
function tokensPeakingAt(peak) {
  const tokens = new Float32Array(256 * 2)
  for (let p = 0; p < 256; p += 1) {
    tokens[p * 2] = p === peak ? 1 : p === peak + 1 ? 0.7 : 0.05
    tokens[p * 2 + 1] = 1
  }
  return tokens
}

function imageApi(overrides = {}) {
  const encoded = []
  const instance = api({
    loadImageIndex: async () => imageFixture(),
    encodeImage: async (source) => {
      encoded.push(source)
      return Float32Array.from(unit([0.7, 0.72]))
    },
    loadPatchTokens: async () => ({ tokens: tokensPeakingAt(100), dim: 2 }),
    loadPixels: async () => picture(40, 40),
    encodeJpeg: async (image) => `jpeg:${image.width}x${image.height}`,
    ...overrides,
  })
  return { instance, encoded }
}

describe('browser similar-image search', () => {
  it('ranks the stored vectors against the chosen image, leaving the image itself out', async () => {
    const body = await imageApi().instance.retrieveSimilar('a', 3, 4)

    expect(body.results.map((r) => r.image_id)).toEqual(['b', 'c', 'd'])
    expect(body.query).toBe('similar:a')
    expect(body.total_candidates).toBe(4)
    expect(body.query_ref).toEqual(expect.any(String))
  })

  it('answers 404 for an image that is not in the index', async () => {
    const error = await rejection(imageApi().instance.retrieveSimilar('zzz'))

    expect(error.response.status).toBe(404)
  })
})

describe('browser upload search', () => {
  it('encodes the upload and ranks every stored image vector', async () => {
    const file = new Blob(['x'])
    const { instance, encoded } = imageApi()

    const body = await instance.retrieveImage(file, 2, 5)

    expect(encoded).toEqual([file])
    // cos(c) = 0.992, cos(b) = 0.988 for the unit query [0.70, 0.72]
    expect(body.results.map((r) => r.image_id)).toEqual(['c', 'b'])
    expect(body.query).toBe('image-query')
    expect(body.query_ref).toEqual(expect.any(String))
  })

  it('answers 501 with a reason when no image encoder was adopted for the browser', async () => {
    const error = await rejection(imageApi({ encodeImage: null }).instance.retrieveImage(new Blob()))

    expect(error.response.status).toBe(501)
    expect(error.response.data.detail).toMatch(/RUN_ME\.bat/)
  })

  it('says the remote site answered with an error, rather than blaming cross-origin rules', async () => {
    const gone = Object.assign(new Error('HTTP 404'), { status: 404 })
    const { instance } = imageApi({
      encodeImage: async () => {
        throw gone
      },
    })

    const error = await rejection(instance.retrieveImageUrl('https://example.com/gone.jpg'))

    expect(error.response.status).toBe(422)
    expect(error.response.data.detail).toMatch(/answered HTTP 404/)
    expect(error.response.data.detail).not.toMatch(/do not let/)
  })

  it('passes a refusal from the encoder through rather than calling it a blocked URL', async () => {
    const refused = new Error('not adopted')
    refused.response = { status: 501, data: { detail: 'no image encoder' } }
    const { instance } = imageApi({
      encodeImage: async () => {
        throw refused
      },
    })

    const error = await rejection(instance.retrieveImageUrl('https://example.com/x.jpg'))

    expect(error.response.status).toBe(501)
  })

  it('refuses an image URL that is not http or https', async () => {
    const error = await rejection(imageApi().instance.retrieveImageUrl('file:///etc/passwd'))

    expect(error.response.status).toBe(422)
  })

  it('explains a URL the browser is not allowed to read, instead of blaming a server', async () => {
    const { instance } = imageApi({
      encodeImage: async () => {
        throw new TypeError('Failed to fetch')
      },
    })

    const error = await rejection(instance.retrieveImageUrl('https://example.com/x.jpg'))

    expect(error.response.status).toBe(422)
    expect(error.response.data.detail).toMatch(/upload it instead/)
  })
})

describe('browser image-query heatmap', () => {
  it('draws the DINOv2 map against the query image that ranked the result', async () => {
    const { instance } = imageApi()
    const { query_ref: ref } = await instance.retrieveImage(new Blob(['x']), 2, 5)

    const body = await instance.getHeatmap('b', '', ref)

    expect(body).toMatchObject({
      image_id: 'b',
      heatmap_base64: 'jpeg:40x40',
      localised: true,
      method: 'dinov2-patch-similarity',
      model: 'facebook/dinov2-base',
    })
  })

  it('answers 410 when the query image it needs is no longer held', async () => {
    const error = await rejection(imageApi().instance.getHeatmap('b', '', 'browser-999'))

    expect(error.response.status).toBe(410)
  })

  it('keeps image search working when only the image heatmap was not adopted', async () => {
    const { instance } = imageApi({ loadPatchTokens: null })
    const { query_ref: ref } = await instance.retrieveSimilar('a', 2, 4)

    const error = await rejection(instance.getHeatmap('b', '', ref))

    expect(error.response.status).toBe(501)
  })
})

describe('stats and health', () => {
  it('reports the exported stats, with no reranker loaded', async () => {
    const stats = await api().getStats()

    expect(stats.rerank_model).toBeNull()
    expect(stats.indexed_images).toBe(5)
  })

  it('reports health from the manifest the vectors are checked against', async () => {
    expect(await api().getHealth()).toMatchObject({ indexed_images: 5 })
  })
})

// The static demo downloads what a visitor's action needs, when it needs it. Opening the
// page used to fetch 25 MB of vectors and a 127 MB model before anything was typed.
describe('what the browser demo downloads, and when', () => {
  function counting() {
    const loads = { index: 0, imageIndex: 0 }
    const instance = api({
      loadIndex: async () => {
        loads.index += 1
        return fixture()
      },
      loadImageIndex: async () => {
        loads.imageIndex += 1
        return imageFixture()
      },
    })
    return { instance, loads }
  }

  it('answers stats and health without downloading any vectors', async () => {
    const { instance, loads } = counting()

    await instance.getStats()
    await instance.getHealth()

    expect(loads).toEqual({ index: 0, imageIndex: 0 })
  })

  it('downloads the image vectors for a similar search and not for a text search', async () => {
    const { instance, loads } = counting()

    await instance.retrieveText('a dog')
    expect(loads).toEqual({ index: 1, imageIndex: 0 })

    await instance.retrieveSimilar('a', 2, 4)
    expect(loads).toEqual({ index: 1, imageIndex: 1 })
  })

  it('starts encoding the first query while the index is still downloading', async () => {
    let finishIndex
    const encoded = []
    const instance = api({
      loadIndex: () => new Promise((resolve) => (finishIndex = () => resolve(fixture()))),
      encodeText: async (query) => {
        encoded.push(query)
        return Float32Array.from(unit([1, 0.1, 0]))
      },
    })

    const pending = instance.retrieveText('a dog')
    await new Promise((resolve) => setTimeout(resolve, 0))

    expect(encoded).toEqual(['a dog'])
    finishIndex()
    expect((await pending).results).toHaveLength(3)
  })

  it('answers 503 when the site was built without the image vectors', async () => {
    const error = await rejection(api({ loadImageIndex: async () => null }).retrieveSimilar('a'))

    expect(error.response.status).toBe(503)
  })
})
