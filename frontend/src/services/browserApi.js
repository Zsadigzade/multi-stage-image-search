import { GEOMETRIES, isInformative, renderOverlay } from '../lib/heatmapRenderer'

const FULL_SYSTEM = 'Run RUN_ME.bat for the full system.'

// backend/heatmap_service.py NOT_LOCALISED, word for word.
const NOT_LOCALISED =
  'This query does not localise in this image: no region of it pushed the ' +
  'similarity score up. The picture is shown without an overlay rather than ' +
  'colouring in noise.'

const TEXT_EMBEDDINGS_KEPT = 32

function httpError(status, detail) {
  const error = new Error(detail)
  error.response = { status, data: { detail } }
  return error
}

function ms(value) {
  return Math.round(value * 10) / 10
}

function now() {
  return typeof performance !== 'undefined' ? performance.now() : Date.now()
}

export function createBrowserApi({
  loadIndex,
  encodeText,
  loadSaliencyBasis,
  loadPixels,
  encodeJpeg,
  baseUrl = '/',
  defaultTopK = 24,
  defaultPool = 50,
}) {
  let index = null
  const textEmbeddings = new Map()

  function embed(query) {
    if (!textEmbeddings.has(query)) {
      const pending = encodeText(query)
      textEmbeddings.set(query, pending)
      pending.catch(() => textEmbeddings.delete(query))
      if (textEmbeddings.size > TEXT_EMBEDDINGS_KEPT) {
        textEmbeddings.delete(textEmbeddings.keys().next().value)
      }
    }
    return textEmbeddings.get(query)
  }

  function ready() {
    if (!index) {
      index = loadIndex().catch((error) => {
        index = null
        throw error
      })
    }
    return index
  }

  function rank(vectors, dim, query) {
    const count = vectors.length / dim
    const scores = new Float32Array(count)
    for (let row = 0; row < count; row += 1) {
      let dot = 0
      const offset = row * dim
      for (let col = 0; col < dim; col += 1) dot += vectors[offset + col] * query[col]
      scores[row] = dot
    }
    const order = Array.from(scores.keys()).sort((a, b) => scores[b] - scores[a])
    return { order, scores }
  }

  // Nothing here has a server to be unreachable. Without a response attached, the UI
  // would tell a visitor to check port 8000.
  async function unavailable(what, work) {
    try {
      return await work()
    } catch (error) {
      if (error?.response) throw error
      throw httpError(503, `The ${what} failed to load in this browser: ${error?.message ?? error}`)
    }
  }

  async function searchText(query, topK, pool) {
    const started = now()
    const { ids, filenames, dim, vectors } = await unavailable('search index', ready)

    const candidates = Math.min(pool ?? defaultPool, ids.length)
    const shown = topK ?? Math.min(defaultTopK, candidates)
    if (shown > candidates) {
      throw httpError(
        422,
        `top_k=${shown} exceeds the ${candidates} candidates stage 1 retrieves. ` +
          `Ask for ${candidates} or fewer, or raise pool.`,
      )
    }

    const encoded = now()
    const embedding = await unavailable('in-browser model', () => embed(query))
    const { order, scores } = rank(vectors, dim, embedding)
    const done = now()

    const results = order.slice(0, shown).map((row) => {
      const score = Math.round(scores[row] * 10000) / 10000
      const url = `${baseUrl}thumbnails/${filenames[row]}`
      return {
        image_id: ids[row],
        filename: filenames[row],
        retrieval_score: score,
        rerank_score: score,
        thumbnail_url: url,
        full_url: url,
      }
    })

    return {
      results,
      total_candidates: candidates,
      retrieval_ms: ms(done - encoded),
      rerank_ms: 0,
      total_ms: ms(done - started),
      query,
      query_ref: null,
    }
  }

  function notYet(what) {
    return async () => {
      throw httpError(501, `${what} is not available in the browser demo yet. ${FULL_SYSTEM}`)
    }
  }

  async function imageAsset(what, imageId, load) {
    try {
      return await load()
    } catch (error) {
      if (error?.status === 404) {
        throw httpError(404, `Image ${imageId} has no ${what} on this site.`)
      }
      throw httpError(503, `The ${what} for ${imageId} failed to load: ${error?.message ?? error}`)
    }
  }

  // The backend's text map is sum_c(tokens * gradient), and the gradient is linear in the
  // text vector, so it equals basis @ text for a per-image basis exported offline
  // (scripts/export_clip_saliency.py). The positive part is drawn unless nothing is
  // positive, exactly as CLIPEncoder.explain_query does.
  async function textHeatmap(imageId, query) {
    const [basis, text, image] = await Promise.all([
      imageAsset('saliency map', imageId, () => loadSaliencyBasis(imageId)),
      unavailable('in-browser model', () => embed(query)),
      imageAsset('picture', imageId, () => loadPixels(imageId)),
    ])

    const geometry = GEOMETRIES['ViT-B/32']
    const patches = geometry.grid[0] * geometry.grid[1]
    const dim = basis.length / patches
    const cam = new Float32Array(patches)
    for (let p = 0; p < patches; p += 1) {
      let sum = 0
      for (let k = 0; k < dim; k += 1) sum += basis[p * dim + k] * text[k]
      cam[p] = sum
    }
    const weights = cam.some((v) => v > 0) ? cam.map((v) => Math.max(v, 0)) : cam
    const localised = isInformative(weights)
    const pixels = localised ? renderOverlay(image, weights, geometry) : image.data

    return {
      heatmap_base64: await encodeJpeg({ width: image.width, height: image.height, data: pixels }),
      image_id: imageId,
      localised,
      reason: localised ? null : NOT_LOCALISED,
      method: 'clip-query-conditional',
      model: 'ViT-B/32',
    }
  }

  async function getHeatmap(imageId, query, queryRef) {
    if (queryRef) {
      throw httpError(501, `The image-query heatmap is not available in the browser demo yet. ${FULL_SYSTEM}`)
    }
    if (!query?.trim()) {
      throw httpError(
        501,
        `A heatmap with no query is the unconditional attention rollout, which the browser demo does not run. ${FULL_SYSTEM}`,
      )
    }
    return textHeatmap(imageId, query)
  }

  async function getStats() {
    return (await ready()).stats
  }

  async function getHealth() {
    const { ids } = await ready()
    return { status: 'ok', indexed_images: ids.length }
  }

  return {
    searchText,
    searchImage: notYet('Image search'),
    searchImageUrl: notYet('Search by image URL'),
    searchSimilar: notYet('Similar-image search'),
    getHeatmap,
    getStats,
    getHealth,
  }
}
