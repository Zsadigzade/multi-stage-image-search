import { describe, it, expect } from 'vitest'
import {
  MODES,
  buildSearchQueryKey,
  canSearch,
  describeError,
  describeQuery,
  heatmapQueryFor,
  looksLikeImageUrl,
} from './search'

// ---------------------------------------------------------------------------
// URL detection
// ---------------------------------------------------------------------------

describe('looksLikeImageUrl', () => {
  it.each([
    'https://example.com/cat.jpg',
    'http://example.com/cat.JPEG',
    'https://cdn.example.com/a/b/c/photo.png?width=200&h=100',
    'https://example.com/x.webp',
    'https://example.com/x.bmp',
    'https://example.com/x.gif',
  ])('accepts %s', (url) => {
    expect(looksLikeImageUrl(url)).toBe(true)
  })

  it.each([
    ['a plain text query', 'a dog on a couch'],
    ['a URL with no image extension', 'https://example.com/gallery'],
    ['a non-image extension', 'https://example.com/report.pdf'],
    ['a bare filename', 'cat.jpg'],
    ['a non-http scheme', 'ftp://example.com/cat.jpg'],
    ['an empty string', ''],
  ])('rejects %s', (_label, value) => {
    expect(looksLikeImageUrl(value)).toBe(false)
  })

  it('does not fire on a sentence that merely mentions an image URL', () => {
    // The regex is anchored at both ends. Unanchored, this sentence would
    // reroute a perfectly good text query to the image endpoint.
    expect(looksLikeImageUrl('find me something like https://example.com/cat.jpg')).toBe(false)
  })

  it('tolerates surrounding whitespace, which a paste usually carries', () => {
    expect(looksLikeImageUrl('  https://example.com/cat.jpg  ')).toBe(true)
  })

  it('does not throw on non-string input', () => {
    expect(looksLikeImageUrl(null)).toBe(false)
    expect(looksLikeImageUrl(undefined)).toBe(false)
    expect(looksLikeImageUrl(42)).toBe(false)
  })
})

// ---------------------------------------------------------------------------
// Query keys
// ---------------------------------------------------------------------------

describe('buildSearchQueryKey', () => {
  it('includes topK, which is what makes the result picker refetch', () => {
    const base = { mode: MODES.TEXT, textQuery: 'a dog' }

    expect(buildSearchQueryKey({ ...base, topK: 10 }))
      .not.toEqual(buildSearchQueryKey({ ...base, topK: 24 }))
  })

  it('includes topK in every mode, not only text', () => {
    const file = new File(['x'], 'a.jpg')
    const cases = [
      { mode: MODES.TEXT, textQuery: 'a dog' },
      { mode: MODES.UPLOAD, imageFile: file },
      { mode: MODES.URL, imageUrl: 'https://example.com/cat.jpg' },
      { mode: MODES.SIMILAR, similarToId: 'img7' },
    ]

    for (const c of cases) {
      expect(buildSearchQueryKey({ ...c, topK: 10 }))
        .not.toEqual(buildSearchQueryKey({ ...c, topK: 50 }))
    }
  })

  it('separates the modes, so switching mode is a different query', () => {
    const keys = [
      buildSearchQueryKey({ mode: MODES.TEXT, textQuery: 'x', topK: 24 }),
      buildSearchQueryKey({ mode: MODES.URL, imageUrl: 'x', topK: 24 }),
      buildSearchQueryKey({ mode: MODES.SIMILAR, similarToId: 'x', topK: 24 }),
    ]
    const serialised = keys.map((k) => JSON.stringify(k))

    expect(new Set(serialised).size).toBe(3)
  })

  it('is stable across calls with the same state', () => {
    const state = { mode: MODES.TEXT, textQuery: 'a dog', topK: 24 }

    expect(buildSearchQueryKey(state)).toEqual(buildSearchQueryKey(state))
  })

  it('does not put the File object itself in the key', () => {
    // Two Files never compare equal, so a File in the key means every render
    // looks like a new query and the app refetches forever.
    const file = new File(['x'], 'a.jpg', { type: 'image/jpeg' })
    const key = buildSearchQueryKey({ mode: MODES.UPLOAD, imageFile: file, topK: 24 })

    expect(key.some((part) => part instanceof File)).toBe(false)
    expect(JSON.stringify(key)).toContain('a.jpg')
  })

  it('distinguishes two uploads that share a filename', () => {
    const a = new File(['small'], 'photo.jpg', { lastModified: 1000 })
    const b = new File(['a much larger body'], 'photo.jpg', { lastModified: 2000 })

    expect(buildSearchQueryKey({ mode: MODES.UPLOAD, imageFile: a, topK: 24 }))
      .not.toEqual(buildSearchQueryKey({ mode: MODES.UPLOAD, imageFile: b, topK: 24 }))
  })

  it('keys a similar-search by the image id', () => {
    expect(buildSearchQueryKey({ mode: MODES.SIMILAR, similarToId: 'img7', topK: 24 }))
      .toEqual(['search', 'similar', 'img7', 24])
  })
})

// ---------------------------------------------------------------------------
// Readiness
// ---------------------------------------------------------------------------

describe('canSearch', () => {
  it('refuses an empty or whitespace-only text query', () => {
    expect(canSearch({ mode: MODES.TEXT, textQuery: '' })).toBe(false)
    expect(canSearch({ mode: MODES.TEXT, textQuery: '   ' })).toBe(false)
    expect(canSearch({ mode: MODES.TEXT, textQuery: 'a dog' })).toBe(true)
  })

  it('requires the input each mode actually sends', () => {
    expect(canSearch({ mode: MODES.UPLOAD, imageFile: null })).toBe(false)
    expect(canSearch({ mode: MODES.UPLOAD, imageFile: new File([''], 'a.jpg') })).toBe(true)
    expect(canSearch({ mode: MODES.URL, imageUrl: null })).toBe(false)
    expect(canSearch({ mode: MODES.SIMILAR, similarToId: null })).toBe(false)
    expect(canSearch({ mode: MODES.SIMILAR, similarToId: 'img1' })).toBe(true)
  })

  it('does not let one mode be satisfied by another mode\'s input', () => {
    // Leftover state from a previous search must not make the current mode look
    // ready — that fires a request with the wrong body.
    expect(canSearch({ mode: MODES.SIMILAR, textQuery: 'a dog', similarToId: null })).toBe(false)
    expect(canSearch({ mode: MODES.UPLOAD, imageUrl: 'https://x/y.jpg', imageFile: null })).toBe(false)
  })
})

// ---------------------------------------------------------------------------
// Heatmap conditioning
// ---------------------------------------------------------------------------

describe('heatmapQueryFor', () => {
  it('returns the text query for a text search', () => {
    expect(heatmapQueryFor({ mode: MODES.TEXT, textQuery: 'a dog' })).toBe('a dog')
  })

  it('returns null for every mode with no words behind it', () => {
    // A filename or an id here would produce a real overlay computed from a
    // meaningless query, which looks exactly like a working feature.
    expect(heatmapQueryFor({ mode: MODES.UPLOAD, textQuery: 'stale' })).toBeNull()
    expect(heatmapQueryFor({ mode: MODES.URL, textQuery: 'stale' })).toBeNull()
    expect(heatmapQueryFor({ mode: MODES.SIMILAR, textQuery: 'stale' })).toBeNull()
  })

  it('returns null for a blank text query', () => {
    expect(heatmapQueryFor({ mode: MODES.TEXT, textQuery: '  ' })).toBeNull()
  })
})

// ---------------------------------------------------------------------------
// Descriptions
// ---------------------------------------------------------------------------

describe('describeQuery', () => {
  it('describes each mode in its own terms', () => {
    expect(describeQuery({ mode: MODES.TEXT, textQuery: 'a dog' })).toBe('a dog')
    expect(describeQuery({ mode: MODES.URL, imageUrl: 'https://x/y.jpg' })).toBe('https://x/y.jpg')
    expect(describeQuery({ mode: MODES.UPLOAD, imageFile: new File([''], 'p.jpg') })).toBe('p.jpg')
    expect(describeQuery({ mode: MODES.SIMILAR, similarToId: 'img7' })).toBe('images like img7')
  })
})

// ---------------------------------------------------------------------------
// Errors
// ---------------------------------------------------------------------------

describe('describeError', () => {
  it('names a rate-limit refusal as one', () => {
    // 429 is a demonstrable feature of this server. Reporting it as a dead
    // backend during a demo is worse than saying nothing.
    const out = describeError({ response: { status: 429, data: {} } })

    expect(out.kind).toBe('rate-limited')
    expect(out.title).toMatch(/too many/i)
  })

  it('distinguishes an unreachable backend from a rejected request', () => {
    expect(describeError({ message: 'Network Error' }).kind).toBe('unreachable')
    expect(describeError({ response: { status: 500, data: {} } }).kind).toBe('error')
  })

  it('reports a 404 as a missing image rather than a failed search', () => {
    expect(describeError({ response: { status: 404, data: {} } }).kind).toBe('not-found')
  })

  it('reports a 503 as the index not being ready', () => {
    expect(describeError({ response: { status: 503, data: {} } }).kind).toBe('unavailable')
  })

  it('prefers the server-supplied detail over the generic text', () => {
    const out = describeError({
      response: { status: 429, data: { detail: 'Rate limit exceeded. Retry in 3s.' } },
    })

    expect(out.detail).toBe('Rate limit exceeded. Retry in 3s.')
  })

  it('survives being handed something that is not an axios error', () => {
    expect(() => describeError(undefined)).not.toThrow()
    expect(describeError(undefined).kind).toBe('unreachable')
  })
})
