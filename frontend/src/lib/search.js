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
// just show the same cached results again and the picker would do nothing.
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
      // A File object cannot go in the key, because two File objects are never
      // equal and it would refetch on every render. Name, size and modified time
      // are enough to tell two uploads apart.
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
