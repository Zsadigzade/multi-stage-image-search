import { describe, it, expect } from 'vitest'
import {
  MAX_BREAKDOWN_TERMS,
  MODES,
  buildRetrievalQueryKey,
  canRetrieve,
  describeError,
  describeQuery,
  heatmapQueryFor,
  looksLikeImageUrl,
  overlappingIds,
  retryUnlessRejected,
  splitQueryTerms,
} from './retrieval'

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

describe('buildRetrievalQueryKey', () => {
  it('includes topK, which is what makes the result picker refetch', () => {
    const base = { mode: MODES.TEXT, textQuery: 'a dog' }

    expect(buildRetrievalQueryKey({ ...base, topK: 10 }))
      .not.toEqual(buildRetrievalQueryKey({ ...base, topK: 24 }))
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
      expect(buildRetrievalQueryKey({ ...c, topK: 10 }))
        .not.toEqual(buildRetrievalQueryKey({ ...c, topK: 50 }))
    }
  })

  it('separates the modes, so switching mode is a different query', () => {
    const keys = [
      buildRetrievalQueryKey({ mode: MODES.TEXT, textQuery: 'x', topK: 24 }),
      buildRetrievalQueryKey({ mode: MODES.URL, imageUrl: 'x', topK: 24 }),
      buildRetrievalQueryKey({ mode: MODES.SIMILAR, similarToId: 'x', topK: 24 }),
    ]
    const serialised = keys.map((k) => JSON.stringify(k))

    expect(new Set(serialised).size).toBe(3)
  })

  it('is stable across calls with the same state', () => {
    const state = { mode: MODES.TEXT, textQuery: 'a dog', topK: 24 }

    expect(buildRetrievalQueryKey(state)).toEqual(buildRetrievalQueryKey(state))
  })

  it('does not put the File object itself in the key', () => {
    const file = new File(['x'], 'a.jpg', { type: 'image/jpeg' })
    const key = buildRetrievalQueryKey({ mode: MODES.UPLOAD, imageFile: file, topK: 24 })

    expect(key.some((part) => part instanceof File)).toBe(false)
    expect(JSON.stringify(key)).toContain('a.jpg')
  })

  it('distinguishes two uploads that share a filename', () => {
    const a = new File(['small'], 'photo.jpg', { lastModified: 1000 })
    const b = new File(['a much larger body'], 'photo.jpg', { lastModified: 2000 })

    expect(buildRetrievalQueryKey({ mode: MODES.UPLOAD, imageFile: a, topK: 24 }))
      .not.toEqual(buildRetrievalQueryKey({ mode: MODES.UPLOAD, imageFile: b, topK: 24 }))
  })

  it('keys a similar-search by the image id', () => {
    expect(buildRetrievalQueryKey({ mode: MODES.SIMILAR, similarToId: 'img7', topK: 24 }))
      .toEqual(['search', 'similar', 'img7', 24, null])
  })

  it('keys the candidate pool too, so widening it refetches', () => {
    const wide = buildRetrievalQueryKey({ mode: MODES.TEXT, textQuery: 'a dog', topK: 10, pool: 200 })
    const narrow = buildRetrievalQueryKey({ mode: MODES.TEXT, textQuery: 'a dog', topK: 10 })

    expect(wide).not.toEqual(narrow)
    expect(wide.at(-1)).toBe(200)
    expect(narrow.at(-1)).toBe(null)
  })
})

describe('canRetrieve', () => {
  it('refuses an empty or whitespace-only text query', () => {
    expect(canRetrieve({ mode: MODES.TEXT, textQuery: '' })).toBe(false)
    expect(canRetrieve({ mode: MODES.TEXT, textQuery: '   ' })).toBe(false)
    expect(canRetrieve({ mode: MODES.TEXT, textQuery: 'a dog' })).toBe(true)
  })

  it('requires the input each mode actually sends', () => {
    expect(canRetrieve({ mode: MODES.UPLOAD, imageFile: null })).toBe(false)
    expect(canRetrieve({ mode: MODES.UPLOAD, imageFile: new File([''], 'a.jpg') })).toBe(true)
    expect(canRetrieve({ mode: MODES.URL, imageUrl: null })).toBe(false)
    expect(canRetrieve({ mode: MODES.SIMILAR, similarToId: null })).toBe(false)
    expect(canRetrieve({ mode: MODES.SIMILAR, similarToId: 'img1' })).toBe(true)
  })

  it('does not let one mode be satisfied by another mode\'s input', () => {
    expect(canRetrieve({ mode: MODES.SIMILAR, textQuery: 'a dog', similarToId: null })).toBe(false)
    expect(canRetrieve({ mode: MODES.UPLOAD, imageUrl: 'https://x/y.jpg', imageFile: null })).toBe(false)
  })
})

describe('heatmapQueryFor', () => {
  it('returns the text query for a text search', () => {
    expect(heatmapQueryFor({ mode: MODES.TEXT, textQuery: 'a dog' })).toBe('a dog')
  })

  it('returns null for every mode with no words behind it', () => {
    expect(heatmapQueryFor({ mode: MODES.UPLOAD, textQuery: 'stale' })).toBeNull()
    expect(heatmapQueryFor({ mode: MODES.URL, textQuery: 'stale' })).toBeNull()
    expect(heatmapQueryFor({ mode: MODES.SIMILAR, textQuery: 'stale' })).toBeNull()
  })

  it('returns null for a blank text query', () => {
    expect(heatmapQueryFor({ mode: MODES.TEXT, textQuery: '  ' })).toBeNull()
  })
})

describe('describeQuery', () => {
  it('describes each mode in its own terms', () => {
    expect(describeQuery({ mode: MODES.TEXT, textQuery: 'a dog' })).toBe('a dog')
    expect(describeQuery({ mode: MODES.URL, imageUrl: 'https://x/y.jpg' })).toBe('https://x/y.jpg')
    expect(describeQuery({ mode: MODES.UPLOAD, imageFile: new File([''], 'p.jpg') })).toBe('p.jpg')
    expect(describeQuery({ mode: MODES.SIMILAR, similarToId: 'img7' })).toBe('images like img7')
  })
})

describe('describeError', () => {
  it('names a rate-limit refusal as one', () => {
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

describe('splitQueryTerms', () => {
  it('splits on the word "and"', () => {
    expect(splitQueryTerms('dog and couch')).toEqual(['dog', 'couch'])
  })

  it('splits on commas', () => {
    expect(splitQueryTerms('dog, couch, lamp')).toEqual(['dog', 'couch', 'lamp'])
  })

  it('falls back to whitespace and drops function words', () => {
    expect(splitQueryTerms('a dog on a couch')).toEqual(['dog', 'couch'])
  })

  it('caps the number of terms, because each one costs a search', () => {
    expect(splitQueryTerms('dog, couch, lamp, table, chair')).toHaveLength(MAX_BREAKDOWN_TERMS)
  })

  it('returns nothing for a query with only one term to break out', () => {
    expect(splitQueryTerms('dog')).toEqual([])
    expect(splitQueryTerms('a dog')).toEqual([])
    expect(splitQueryTerms('   ')).toEqual([])
    expect(splitQueryTerms(null)).toEqual([])
  })

  it('does not repeat a term that appears twice', () => {
    expect(splitQueryTerms('dog and dog')).toEqual([])
    expect(splitQueryTerms('dog and couch and dog')).toEqual(['dog', 'couch'])
  })
})

describe('overlappingIds', () => {
  const rows = (...ids) => ids.map((id) => ({ image_id: id }))

  it('finds the images every term agrees on', () => {
    expect([...overlappingIds([rows('a', 'b'), rows('b', 'c')])]).toEqual(['b'])
  })

  it('is empty when the terms share nothing, which is the failure being shown', () => {
    expect(overlappingIds([rows('a', 'b'), rows('c', 'd')]).size).toBe(0)
  })

  it('does not count one term twice for a duplicated id', () => {
    expect(overlappingIds([rows('a', 'a'), rows('b')]).size).toBe(0)
  })

  it('tolerates a term whose search has not resolved yet', () => {
    expect([...overlappingIds([rows('a'), undefined, rows('a')])]).toEqual(['a'])
  })
})

describe('retryUnlessRejected', () => {
  const failure = (status) => Object.assign(new Error('x'), status ? { response: { status } } : {})

  it.each([400, 404, 410, 422, 429, 501])(
    'does not retry a %i: the API has answered, and asking again at once gets the same answer',
    (status) => {
      expect(retryUnlessRejected(0, failure(status))).toBe(false)
    },
  )

  it('retries a server error or a network failure once', () => {
    expect(retryUnlessRejected(0, failure(503))).toBe(true)
    expect(retryUnlessRejected(0, failure())).toBe(true)
    expect(retryUnlessRejected(1, failure(503))).toBe(false)
  })
})
