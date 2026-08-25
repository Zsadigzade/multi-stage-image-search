/**
 * Search-mode logic, extracted from App.jsx so it can be tested without a DOM.
 *
 * Both functions here were previously expressions inside the component: the
 * URL sniff inline in handleTextSearch, and the query key inline in the render
 * body. Neither was reachable from a test without mounting the whole app and a
 * QueryClientProvider, which is why neither had one.
 */

/** The four things a search can be. */
export const MODES = {
  TEXT: 'text',
  UPLOAD: 'upload',
  URL: 'url',
  SIMILAR: 'similar',
}

/**
 * Does this look like a URL pointing at an image file?
 *
 * Kept deliberately narrow. It decides whether typing something switches the
 * app into a different search mode, and a false positive means a user's text
 * query is silently sent to a completely different endpoint. The caller is
 * responsible for making that switch visible — see MODE_LABELS.
 *
 * @param {string} value
 * @returns {boolean}
 */
export function looksLikeImageUrl(value) {
  if (typeof value !== 'string') return false
  return /^https?:\/\/.+\.(jpg|jpeg|png|webp|bmp|gif)(\?.*)?$/i.test(value.trim())
}

/**
 * The TanStack Query key for a search.
 *
 * `topK` is part of the key on purpose: it is what makes the result-count
 * picker refetch instead of re-rendering the same cached ten results. Drop it
 * and the picker becomes decorative, which is exactly what happened to `top_k`
 * on the server side before it was pinned by a test.
 *
 * @param {object} state
 * @param {string} state.mode - one of MODES
 * @param {string} [state.textQuery]
 * @param {File}   [state.imageFile]
 * @param {string} [state.imageUrl]
 * @param {string} [state.similarToId]
 * @param {number} state.topK
 * @returns {Array} a stable, serialisable query key
 */
export function buildSearchQueryKey({
  mode,
  textQuery = '',
  imageFile = null,
  imageUrl = null,
  similarToId = null,
  topK,
}) {
  switch (mode) {
    case MODES.SIMILAR:
      return ['search', MODES.SIMILAR, similarToId, topK]
    case MODES.URL:
      return ['search', MODES.URL, imageUrl, topK]
    case MODES.UPLOAD:
      // The File itself cannot go in a key — two different files picked in the
      // same session would compare unequal on every render and refetch forever.
      // Name plus size plus mtime is the cheapest thing that distinguishes two
      // uploads without holding the bytes.
      return [
        'search',
        MODES.UPLOAD,
        imageFile ? `${imageFile.name}:${imageFile.size}:${imageFile.lastModified}` : null,
        topK,
      ]
    case MODES.TEXT:
    default:
      return ['search', MODES.TEXT, textQuery, topK]
  }
}

/**
 * Is there enough state to actually run a search in this mode?
 *
 * @param {object} state - same shape as buildSearchQueryKey's argument
 * @returns {boolean}
 */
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

/**
 * What the user typed or picked, for display.
 *
 * @param {object} state
 * @returns {string}
 */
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

/**
 * The text query a heatmap should be conditioned on, or null if there is none.
 *
 * Only a text search has one. An upload, a URL and a similar-search have no
 * words behind them, and passing a filename or an id here would produce a
 * heatmap conditioned on "000000391895.jpg" — a real overlay, computed from a
 * meaningless query, which is precisely the failure this project has already
 * shipped once.
 *
 * @param {object} state
 * @returns {string|null}
 */
export function heatmapQueryFor({ mode, textQuery = '' }) {
  if (mode !== MODES.TEXT) return null
  return textQuery.trim() ? textQuery : null
}

/**
 * Turn an axios failure into something worth showing a user.
 *
 * The single "Search failed. Is the backend running?" string was wrong for two
 * of the three cases it covered. A rate-limit refusal in particular is a
 * demonstrable feature of this server, and reporting it as a dead backend
 * during a live demo is worse than saying nothing.
 *
 * @param {any} error - an axios error, or anything else that got thrown
 * @returns {{kind: string, title: string, detail: string}}
 */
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
