// Search mode helpers. These used to be written inline inside App.jsx, but then
// testing them meant rendering the whole app, so they live here instead.

// The four kinds of search.
export const MODES = {
  TEXT: 'text',
  UPLOAD: 'upload',
  URL: 'url',
  SIMILAR: 'similar',
}

// Does this look like a link to an image file? The pattern is strict on purpose,
// because a wrong guess here sends the user's text query to the wrong endpoint.
// The search bar shows which mode it picked.
export function looksLikeImageUrl(value) {
  if (typeof value !== 'string') return false
  return /^https?:\/\/.+\.(jpg|jpeg|png|webp|bmp|gif)(\?.*)?$/i.test(value.trim())
}

// The cache key TanStack Query uses for a search.
//
// topK has to be in the key. Without it, changing the number of results would
// just show the same cached results again and the picker would do nothing. The
// same goes for pool: it changes what stage 1 retrieves, so two pools are two
// different searches even for the same words.
export function buildSearchQueryKey({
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
      // A File object cannot go in the key, because two File objects are never
      // equal and it would refetch on every render. Name, size and modified time
      // are enough to tell two uploads apart.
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

// Do we have enough to actually run a search in this mode?
export function canSearch({ mode, textQuery = '', imageFile = null, imageUrl = null, similarToId = null }) {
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

// What to show the user as "you searched for this".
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

// Which text the heatmap should be based on, or null if there is none.
//
// Only a text search has real words behind it. Sending a filename or an image id
// here would still draw a heatmap, but it would be a heatmap for the text
// "000000391895.jpg", which means nothing.
export function heatmapQueryFor({ mode, textQuery = '' }) {
  if (mode !== MODES.TEXT) return null
  return textQuery.trim() ? textQuery : null
}

// Turn an axios error into a message that is worth showing.
//
// There used to be one message for everything: "Search failed. Is the backend
// running?". That is wrong for a rate limit or a missing image, and it looks bad
// in a demo when the server is fine.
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

// Which set of score anchors applies to a search mode.
//
// A CLIP cosine is not a percentage, and text and image queries do not even
// produce the same quantity: a text query against this index scores about 0.24
// for nonsense and 0.34 for a good match, while an image query against stored
// image embeddings runs 0.64 to 0.94 because both sides are in the same modality.
// Uploads, URLs and "more like this" all end up comparing an image embedding to
// image embeddings, so they share one scale, and text gets its own.
export function scaleModeFor(mode) {
  return mode === MODES.TEXT ? 'text' : 'image'
}

// Put a raw cosine on 0..1 between the measured floor and ceiling for its mode.
//
// Returns null when the anchors were not shipped, which the caller must render as
// "no bar", not as a bar at zero. The same arithmetic lives in
// backend/score_scale.py, which the Python tests pin; this copy exists so the bar
// can be drawn without a second request.
export function scoreStrength(score, anchors, mode) {
  if (!anchors) return null
  const band = anchors[scaleModeFor(mode)]
  if (!band) return null
  const span = band.ceiling - band.floor
  if (!(span > 0)) return null
  return Math.max(0, Math.min(1, (score - band.floor) / span))
}

// Function words dropped when a query is broken into terms. A fixed list, not a
// parser and not a part-of-speech tagger: the breakdown is a diagnostic the user
// asks for explicitly, so it can afford to be obvious and wrong at the edges
// rather than clever and unexplainable.
const FUNCTION_WORDS = new Set([
  'a', 'an', 'the', 'of', 'on', 'in', 'at', 'with', 'and', 'or',
  'to', 'for', 'is', 'are', 'near', 'next', 'by',
])

// The most terms a breakdown will run. Each one costs a full search, so this is
// a budget as much as a design choice.
export const MAX_BREAKDOWN_TERMS = 3

// Split a query into the terms a breakdown should search separately.
//
// Two-term queries are where this system is measurably weakest: P@10 is 86.3% on
// single nouns and 15.1% on pairs like `dog and couch`. Searching each term on
// its own and showing where the results overlap makes that failure visible
// instead of leaving it as a number in a report.
//
// Commas and the word "and" are the split points, because that is how people
// write a compound query. If neither appears, fall back to whitespace and drop
// the function words, so `a dog on a couch` still yields dog and couch.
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

// Which image ids came back for more than one term.
//
// This is the whole point of the breakdown: CLIP handles each concept well on its
// own and composes them badly, so a pair query often returns images matching one
// term or the other and few matching both. The overlap is that gap, counted.
export function overlappingIds(resultsByTerm) {
  const counts = new Map()
  for (const rows of resultsByTerm) {
    for (const id of new Set((rows ?? []).map((r) => r.image_id))) {
      counts.set(id, (counts.get(id) ?? 0) + 1)
    }
  }
  return new Set([...counts.entries()].filter(([, n]) => n > 1).map(([id]) => id))
}
