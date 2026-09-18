import { GEOMETRIES, isInformative, renderOverlay } from '../lib/heatmapRenderer'

const FULL_SYSTEM = 'Run RUN_ME.bat for the full system.'

// backend/heatmap_service.py NOT_LOCALISED, word for word.
const NOT_LOCALISED =
  'This query does not localise in this image: no region of it pushed the ' +
  'similarity score up. The picture is shown without an overlay rather than ' +
  'colouring in noise.'

const TEXT_EMBEDDINGS_KEPT = 32
const QUERY_REFS_KEPT = 16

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

function remember(map, key, value, limit) {
  map.set(key, value)
  if (map.size > limit) map.delete(map.keys().next().value)
}

// One download however many requests wait on it. A failed download is not remembered,
// so the next request tries again.
function once(load) {
  let pending = null
  return () => {
    pending ??= load().catch((error) => {
      pending = null
      throw error
    })
    return pending
  }
}

// Each download waits for the first action that needs it: the manifest answers stats and
// health, the text vectors wait for a text search, the image vectors for an image-space
// search. Opening the page used to fetch all of them.
export function createBrowserApi({
  loadManifest,
  loadIndex,
  loadImageIndex = null,
  encodeText,
  loadSaliencyBasis,
  loadPixels,
  encodeJpeg,
  encodeImage = null,
  loadPatchTokens = null,
  baseUrl = '/',
  defaultTopK = 24,
  defaultPool = 50,
}) {
  const manifest = once(loadManifest)
  const ready = once(loadIndex)
  const imageReady = once(async () => (loadImageIndex ? loadImageIndex() : null))
  const textEmbeddings = new Map()
  const queryRefs = new Map()
  let refCounter = 0

  function embed(query) {
    if (!textEmbeddings.has(query)) {
      const pending = encodeText(query)
      remember(textEmbeddings, query, pending, TEXT_EMBEDDINGS_KEPT)
      pending.catch(() => textEmbeddings.delete(query))
    }
    return textEmbeddings.get(query)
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

  function limits(topK, pool, available) {
    const candidates = Math.min(pool ?? defaultPool, available)
    const shown = topK ?? Math.min(defaultTopK, candidates)
    if (shown > candidates) {
      throw httpError(
        422,
        `top_k=${shown} exceeds the ${candidates} candidates stage 1 retrieves. ` +
          `Ask for ${candidates} or fewer, or raise pool.`,
      )
    }
    return { candidates, shown }
  }

  // Exact cosine over every stored vector: the stored rows and the query are unit length.
  // Stage 2 on the laptop is exact cosine in the same space, so the order is the same.
  function rank(vectors, dim, query, excludeRow = -1) {
    const count = vectors.length / dim
    const scores = new Float32Array(count)
    for (let row = 0; row < count; row += 1) {
      let dot = 0
      const offset = row * dim
      for (let col = 0; col < dim; col += 1) dot += vectors[offset + col] * query[col]
      scores[row] = dot
    }
    const order = Array.from(scores.keys())
      .filter((row) => row !== excludeRow)
      .sort((a, b) => scores[b] - scores[a])
    return { order, scores }
  }

  function respond({ ids, filenames }, { order, scores }, shown, candidates, extra) {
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
    return { results, total_candidates: candidates, rerank_ms: 0, query_ref: null, ...extra }
  }

  // On a first search the model and the vectors download together, not one after the other.
  async function retrieveText(query, topK, pool) {
    const started = now()
    const [loaded, embedding] = await Promise.all([
      unavailable('search index', ready),
      unavailable('in-browser model', () => embed(query)),
    ])
    const { candidates, shown } = limits(topK, pool, loaded.ids.length)
    const ranked = rank(loaded.vectors, loaded.dim, embedding)
    const done = now()

    return respond(loaded, ranked, shown, candidates, {
      retrieval_ms: ms(done - started),
      total_ms: ms(done - started),
      query,
    })
  }

  function holdQuery(embedding) {
    refCounter += 1
    const ref = `browser-${refCounter}`
    remember(queryRefs, ref, embedding, QUERY_REFS_KEPT)
    return ref
  }

  async function imageSpace() {
    const [meta, image] = await Promise.all([
      unavailable('search index', manifest),
      unavailable('image index', imageReady),
    ])
    if (!image) {
      throw httpError(503, `This site was built without the image index. ${FULL_SYSTEM}`)
    }
    return { ...meta, ...image }
  }

  async function searchByEmbedding(loaded, embedding, topK, pool, excludeRow, started, query) {
    const available = loaded.ids.length - (excludeRow >= 0 ? 1 : 0)
    const { candidates, shown } = limits(topK, pool, available)
    const searched = now()
    const ranked = rank(loaded.imageVectors, loaded.imageDim, embedding, excludeRow)
    const done = now()
    return respond(loaded, ranked, shown, candidates, {
      retrieval_ms: ms(done - searched),
      total_ms: ms(done - started),
      query,
      query_ref: holdQuery(embedding),
    })
  }

  async function retrieveSimilar(imageId, topK, pool) {
    const started = now()
    const loaded = await imageSpace()
    const row = loaded.ids.indexOf(imageId)
    if (row < 0) throw httpError(404, `Image ${imageId} is not in the index.`)
    const offset = row * loaded.imageDim
    const embedding = loaded.imageVectors.slice(offset, offset + loaded.imageDim)
    return searchByEmbedding(loaded, embedding, topK, pool, row, started, `similar:${imageId}`)
  }

  function requireImageEncoder() {
    if (!encodeImage) {
      throw httpError(501, `Image queries are not available in the browser demo. ${FULL_SYSTEM}`)
    }
  }

  async function retrieveImage(file, topK, pool) {
    requireImageEncoder()
    const started = now()
    const loaded = await imageSpace()
    const embedding = await unavailable('in-browser image model', () => encodeImage(file))
    return searchByEmbedding(loaded, embedding, topK, pool, -1, started, 'image-query')
  }

  async function retrieveImageUrl(url, topK, pool) {
    requireImageEncoder()
    let parsed
    try {
      parsed = new URL(url)
    } catch {
      throw httpError(422, `${url} is not a URL.`)
    }
    if (!['http:', 'https:'].includes(parsed.protocol)) {
      throw httpError(422, 'Only http and https image URLs can be searched.')
    }
    const started = now()
    const loaded = await imageSpace()
    let embedding
    try {
      embedding = await encodeImage(parsed.href)
    } catch (error) {
      if (error?.response) throw error
      if (error?.status) {
        throw httpError(422, `The site hosting that image answered HTTP ${error.status}.`)
      }
      throw httpError(
        422,
        'This browser could not read that image: most sites do not let other pages ' +
          'download their pictures. Save the image and upload it instead. ' +
          `(${error?.message ?? error})`,
      )
    }
    return searchByEmbedding(loaded, embedding, topK, pool, -1, started, url)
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

  async function drawn(imageId, image, weights, geometry, method, model) {
    const localised = isInformative(weights)
    const pixels = localised ? renderOverlay(image, weights, geometry) : image.data
    return {
      heatmap_base64: await encodeJpeg({ width: image.width, height: image.height, data: pixels }),
      image_id: imageId,
      localised,
      reason: localised ? null : NOT_LOCALISED,
      method,
      model,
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
    return drawn(imageId, image, weights, geometry, 'clip-query-conditional', 'ViT-B/32')
  }

  // DinoEncoder.patch_similarity: unit patch tokens against the unit query vector, minus
  // the map's own mean.
  async function imageHeatmap(imageId, reference) {
    const [{ tokens, dim }, image] = await Promise.all([
      unavailable('in-browser image model', () => loadPatchTokens(imageId)),
      imageAsset('picture', imageId, () => loadPixels(imageId)),
    ])
    const patches = tokens.length / dim
    const similarity = new Float32Array(patches)
    let total = 0
    for (let p = 0; p < patches; p += 1) {
      let norm = 0
      for (let c = 0; c < dim; c += 1) norm += tokens[p * dim + c] ** 2
      norm = Math.sqrt(norm) || 1
      let dot = 0
      for (let c = 0; c < dim; c += 1) dot += (tokens[p * dim + c] / norm) * reference[c]
      similarity[p] = dot
      total += dot
    }
    const mean = total / patches
    const weights = similarity.map((v) => v - mean)
    return drawn(imageId, image, weights, GEOMETRIES.dinov2, 'dinov2-patch-similarity', 'facebook/dinov2-base')
  }

  async function getHeatmap(imageId, query, queryRef) {
    if (queryRef) {
      const reference = queryRefs.get(queryRef)
      if (!reference) {
        throw httpError(410, 'The query image behind this map is no longer held. Search again.')
      }
      if (!loadPatchTokens) {
        throw httpError(501, `The image-query heatmap is not available in the browser demo. ${FULL_SYSTEM}`)
      }
      return imageHeatmap(imageId, reference)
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
    return (await manifest()).stats
  }

  async function getHealth() {
    const { ids } = await manifest()
    return { status: 'ok', indexed_images: ids.length }
  }

  return {
    retrieveText,
    retrieveImage,
    retrieveImageUrl,
    retrieveSimilar,
    getHeatmap,
    getStats,
    getHealth,
  }
}
