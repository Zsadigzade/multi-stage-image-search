const FULL_SYSTEM = 'Run RUN_ME.bat for the full system.'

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
  baseUrl = '/',
  defaultTopK = 24,
  defaultPool = 50,
}) {
  let index = null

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
    const embedding = await unavailable('in-browser model', () => encodeText(query))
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
    getHeatmap: notYet('The heatmap'),
    getStats,
    getHealth,
  }
}
