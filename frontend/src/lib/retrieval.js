export const MODES = {
  TEXT: 'text',
  UPLOAD: 'upload',
  URL: 'url',
  SIMILAR: 'similar',
}

export function looksLikeImageUrl(value) {
  if (typeof value !== 'string') return false
  return /^https?:\/\/.+\.(jpg|jpeg|png|webp|bmp|gif)(\?.*)?$/i.test(value.trim())
}

export function buildRetrievalQueryKey({
  mode,
  textQuery = '',
  imageFile = null,
  imageUrl = null,
  similarToId = null,
  topK,
  pool = null,
}) {
  switch (mode) {
    case MODES.SIMILAR:
      return ['search', MODES.SIMILAR, similarToId, topK, pool]
    case MODES.URL:
      return ['search', MODES.URL, imageUrl, topK, pool]
    case MODES.UPLOAD:
      return [
        'search',
        MODES.UPLOAD,
        imageFile ? `${imageFile.name}:${imageFile.size}:${imageFile.lastModified}` : null,
        topK,
        pool,
      ]
    case MODES.TEXT:
    default:
      return ['search', MODES.TEXT, textQuery, topK, pool]
  }
}

export function canRetrieve({ mode, textQuery = '', imageFile = null, imageUrl = null, similarToId = null }) {
  switch (mode) {
    case MODES.SIMILAR:
      return Boolean(similarToId)
    case MODES.URL:
      return Boolean(imageUrl)
    case MODES.UPLOAD:
      return Boolean(imageFile)
    case MODES.TEXT:
    default:
      return textQuery.trim().length > 0
  }
}

export function describeQuery({ mode, textQuery = '', imageFile = null, imageUrl = null, similarToId = null }) {
  switch (mode) {
    case MODES.SIMILAR:
      return `images like ${similarToId}`
    case MODES.URL:
      return imageUrl || ''
    case MODES.UPLOAD:
      return imageFile?.name || 'uploaded image'
    case MODES.TEXT:
    default:
      return textQuery
  }
}

export function heatmapQueryFor({ mode, textQuery = '' }) {
  if (mode !== MODES.TEXT) return null
  return textQuery.trim() ? textQuery : null
}

export function describeError(error) {
  const status = error?.response?.status
  const detail = error?.response?.data?.detail

  if (status === 429) {
    return {
      kind: 'rate-limited',
      title: 'Too many searches',
      detail: detail || 'The server is rate-limiting this client. Wait a few seconds and try again.',
    }
  }
  if (status === 404) {
    return {
      kind: 'not-found',
      title: 'Not in the index',
      detail: detail || 'That image is not part of the indexed corpus.',
    }
  }
  if (status === 503) {
    return {
      kind: 'unavailable',
      title: 'Search engine not ready',
      detail: detail || 'The index is still loading, or no images are indexed yet.',
    }
  }
  if (!error?.response) {
    return {
      kind: 'unreachable',
      title: 'Cannot reach the backend',
      detail: 'No response from the API. Check that the server is running on port 8000.',
    }
  }
  return {
    kind: 'error',
    title: `Search failed (${status})`,
    detail: detail || 'The server rejected the request.',
  }
}

// A 4xx is the API's answer, not a hiccup: an image with no map, a query image no longer
// held, a request the rate limiter refused. So is a 501 from the static demo, which says
// a feature does not run there. Retrying those only delays the reason by a second, and a
// 429 retried at once spends more of the budget it was refused for.
export function retryUnlessRejected(failureCount, error) {
  const status = error?.response?.status
  if ((status >= 400 && status < 500) || status === 501) return false
  return failureCount < 1
}

export function scaleModeFor(mode) {
  return mode === MODES.TEXT ? 'text' : 'image'
}

export function scoreStrength(score, anchors, mode) {
  if (!anchors) return null
  const band = anchors[scaleModeFor(mode)]
  if (!band) return null
  const span = band.ceiling - band.floor
  if (!(span > 0)) return null
  return Math.max(0, Math.min(1, (score - band.floor) / span))
}

const FUNCTION_WORDS = new Set([
  'a', 'an', 'the', 'of', 'on', 'in', 'at', 'with', 'and', 'or',
  'to', 'for', 'is', 'are', 'near', 'next', 'by',
])

export const MAX_BREAKDOWN_TERMS = 3

export function splitQueryTerms(text) {
  if (typeof text !== 'string') return []
  const cleaned = text.trim().toLowerCase()
  if (!cleaned) return []

  let parts = cleaned.split(/\s*,\s*|\s+and\s+/).filter(Boolean)
  if (parts.length < 2) {
    parts = cleaned.split(/\s+/).filter((w) => w.length > 1 && !FUNCTION_WORDS.has(w))
  }

  const seen = new Set()
  const terms = []
  for (const part of parts.map((p) => p.trim()).filter(Boolean)) {
    if (seen.has(part)) continue
    seen.add(part)
    terms.push(part)
    if (terms.length === MAX_BREAKDOWN_TERMS) break
  }
  return terms.length > 1 ? terms : []
}

export function overlappingIds(resultsByTerm) {
  const counts = new Map()
  for (const rows of resultsByTerm) {
    for (const id of new Set((rows ?? []).map((r) => r.image_id))) {
      counts.set(id, (counts.get(id) ?? 0) + 1)
    }
  }
  return new Set([...counts.entries()].filter(([, n]) => n > 1).map(([id]) => id))
}
