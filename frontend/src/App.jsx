import { useState, useCallback } from 'react'
import { useQuery } from '@tanstack/react-query'
import { searchText, searchImage, searchImageUrl, searchSimilar, getStats } from './services/api'
import {
  MODES,
  buildSearchQueryKey,
  canSearch,
  describeError,
  describeQuery,
  heatmapQueryFor,
  looksLikeImageUrl,
  scaleModeFor,
  splitQueryTerms,
} from './lib/search'
import SearchBar from './components/SearchBar'
import ResultsGrid from './components/ResultsGrid'
import SkeletonGrid from './components/SkeletonGrid'
import PipelineStats from './components/PipelineStats'
import QueryBreakdown from './components/QueryBreakdown'
import ImagePreviewModal from './components/ImagePreviewModal'
import { BarChart2, AlertTriangle, Type, Upload, Link2, Images, Split } from 'lucide-react'

const RESULT_COUNTS = [10, 24, 50]

const POOL_SIZES = [
  { value: null, label: '50 (default)' },
  { value: 100, label: '100' },
  { value: 200, label: '200' },
]

const EXAMPLE_QUERIES = [
  { query: 'a red double decker bus', note: 'a single subject, which is what it handles best' },
  { query: 'giraffe', note: 'one noun, 86% of the top 10 are usually right' },
  { query: 'pizza on a wooden table', note: 'a scene, harder than one noun' },
  { query: 'a dog and a couch', note: 'two things at once, where it drops to about 15%' },
  { query: 'someone skiing downhill', note: 'an action rather than an object' },
]

const MODE_LABELS = {
  [MODES.TEXT]: { label: 'text query', Icon: Type },
  [MODES.UPLOAD]: { label: 'uploaded image', Icon: Upload },
  [MODES.URL]: { label: 'image URL', Icon: Link2 },
  [MODES.SIMILAR]: { label: 'similar to result', Icon: Images },
}

export default function App() {
  const [textQuery, setTextQuery] = useState('')
  const [imageFile, setImageFile] = useState(null)
  const [imageUrl, setImageUrl] = useState(null)
  const [similarToId, setSimilarToId] = useState(null)
  const [previewUrl, setPreviewUrl] = useState(null)
  const [searchMode, setSearchMode] = useState(MODES.TEXT)
  const [showBreakdown, setShowBreakdown] = useState(false)
  const [pool, setPool] = useState(null)
  const [triggered, setTriggered] = useState(false)
  const [topK, setTopK] = useState(24)

  const [autoSwitchedFrom, setAutoSwitchedFrom] = useState(null)

  const [previewTarget, setPreviewTarget] = useState(null)

  const { data: stats } = useQuery({
    queryKey: ['stats'],
    queryFn: getStats,
    refetchInterval: 30_000,
  })

  const searchState = { mode: searchMode, textQuery, imageFile, imageUrl, similarToId, topK, pool }

  const {
    data: searchResults,
    isLoading,
    isError,
    error,
  } = useQuery({
    queryKey: buildSearchQueryKey(searchState),
    queryFn: () => {
      switch (searchMode) {
        case MODES.SIMILAR:
          return searchSimilar(similarToId, topK, pool)
        case MODES.URL:
          return searchImageUrl(imageUrl, topK, pool)
        case MODES.UPLOAD:
          return searchImage(imageFile, topK, pool)
        default:
          return searchText(textQuery, topK, pool)
      }
    },
    enabled: triggered && canSearch(searchState),
    staleTime: 1000 * 60,
    retry: false,
  })

  const resetQueryInputs = useCallback(() => {
    setImageFile(null)
    setImageUrl(null)
    setSimilarToId(null)
    setAutoSwitchedFrom(null)
    setShowBreakdown(false)
  }, [])

  const handleTextSearch = useCallback((query) => {
    const trimmed = query.trim()

    if (looksLikeImageUrl(trimmed)) {
      resetQueryInputs()
      setImageUrl(trimmed)
      setPreviewUrl(trimmed)
      setAutoSwitchedFrom(trimmed)
      setSearchMode(MODES.URL)
      setTextQuery('')
      setTriggered(true)
      return
    }

    resetQueryInputs()
    setPreviewUrl(null)
    setTextQuery(trimmed)
    setSearchMode(MODES.TEXT)
    setTriggered(true)
  }, [resetQueryInputs])

  const handleSearchAsTextInstead = useCallback(() => {
    const query = autoSwitchedFrom
    resetQueryInputs()
    setPreviewUrl(null)
    setTextQuery(query)
    setSearchMode(MODES.TEXT)
    setTriggered(true)
  }, [autoSwitchedFrom, resetQueryInputs])

  const handleImageSearch = useCallback((file, objectUrl) => {
    resetQueryInputs()
    setImageFile(file)
    setPreviewUrl(objectUrl)
    setSearchMode(MODES.UPLOAD)
    setTextQuery('')
    setTriggered(true)
  }, [resetQueryInputs])

  const handleSimilarSearch = useCallback((result) => {
    resetQueryInputs()
    setSimilarToId(result.image_id)
    setPreviewUrl(result.thumbnail_url)
    setSearchMode(MODES.SIMILAR)
    setTextQuery('')
    setTriggered(true)
  }, [resetQueryInputs])

  const handleClear = useCallback(() => {
    resetQueryInputs()
    setTextQuery('')
    setPreviewUrl(null)
    setSearchMode(MODES.TEXT)
    setTriggered(false)
  }, [resetQueryInputs])

  const handleOpenPreview = useCallback((result, index) => {
    setPreviewTarget({
      imageId: result.image_id,
      filename: result.filename,
      thumbnailUrl: result.thumbnail_url,
      fullUrl: result.full_url,
      rank: typeof index === 'number' ? index + 1 : undefined,
      total: searchResults?.results?.length,
      retrievalScore: result.retrieval_score,
      rerankScore: result.rerank_score,
      query: heatmapQueryFor({ mode: searchMode, textQuery }),
    })
  }, [searchMode, textQuery, searchResults])

  const handleSimilarFromPreview = useCallback((imageId) => {
    const result = searchResults?.results?.find((r) => r.image_id === imageId)
    if (!result) return
    setPreviewTarget(null)
    handleSimilarSearch(result)
  }, [searchResults, handleSimilarSearch])

  const hasResults = searchResults?.results?.length > 0
  const showEmpty = triggered && !isLoading && !isError && !hasResults
  const mode = MODE_LABELS[searchMode]

  const scoreScale = { anchors: stats?.score_anchors ?? null, mode: searchMode }
  const scoreBand = stats?.score_anchors?.[scaleModeFor(searchMode)] ?? null

  const breakdownTerms = searchMode === MODES.TEXT ? splitQueryTerms(textQuery) : []
  const described = describeQuery(searchState)
  const failure = isError ? describeError(error) : null

  return (
    <div className="min-h-screen flex flex-col">
      <header className="sticky top-0 z-30 bg-gray-950/90 backdrop-blur border-b border-gray-800 px-4 py-3">
        <div className="max-w-6xl mx-auto flex items-center gap-4">
          <div className="flex-shrink-0">
            <span className="text-primary-400 font-bold text-lg tracking-tight">
              ImageSearch
            </span>
          </div>

          <div className="flex-1 max-w-2xl">
            <SearchBar
              value={textQuery}
              onTextSearch={handleTextSearch}
              onImageSearch={handleImageSearch}
              onClear={handleClear}
              imagePreviewUrl={previewUrl}
              isLoading={isLoading}
            />
          </div>

          {stats && (
            <div className="hidden sm:flex items-center gap-1.5 text-xs text-gray-500 flex-shrink-0">
              <BarChart2 size={12} />
              <span>{stats.indexed_images?.toLocaleString()} images</span>
            </div>
          )}
        </div>
      </header>

      <main className="flex-1 max-w-6xl mx-auto w-full px-4 py-6">
        {triggered && (
          <div
            className="flex flex-wrap items-center gap-2 mb-3 text-xs"
            data-testid="mode-chip"
          >
            <span className="inline-flex items-center gap-1.5 bg-gray-800/80 border border-gray-700
                             rounded-full px-2.5 py-1 text-gray-300">
              <mode.Icon size={12} className="text-primary-400" />
              Searching by {mode.label}
            </span>
            <span className="text-gray-500 truncate max-w-md" title={described}>
              {described}
            </span>

            {autoSwitchedFrom && (
              <button
                onClick={handleSearchAsTextInstead}
                className="text-primary-400 hover:text-primary-300 underline underline-offset-2"
              >
                search this as text instead
              </button>
            )}
          </div>
        )}

        {searchResults && !isLoading && (
          <PipelineStats
            results={searchResults}
            topK={topK}
            counts={RESULT_COUNTS}
            onTopKChange={setTopK}
            pool={pool}
            pools={POOL_SIZES}
            onPoolChange={setPool}
          />
        )}

        {hasResults && !isLoading && breakdownTerms.length > 1 && !showBreakdown && (
          <button
            type="button"
            onClick={() => setShowBreakdown(true)}
            data-testid="breakdown-button"
            className="mb-4 flex items-center gap-1.5 text-xs text-gray-400
                       hover:text-primary-300 transition-colors"
          >
            <Split size={13} />
            Search each term on its own ({breakdownTerms.join(', ')})
          </button>
        )}
        {hasResults && showBreakdown && breakdownTerms.length > 1 && (
          <QueryBreakdown terms={breakdownTerms} onClose={() => setShowBreakdown(false)} />
        )}

        {failure && (
          <div
            className="card p-5 flex items-start gap-3 border-red-900/50"
            data-testid={`error-${failure.kind}`}
          >
            <AlertTriangle size={18} className="text-red-400 flex-shrink-0 mt-0.5" />
            <div>
              <p className="text-sm font-medium text-red-300">{failure.title}</p>
              <p className="text-xs text-gray-400 mt-1">{failure.detail}</p>
            </div>
          </div>
        )}

        {isLoading && <SkeletonGrid count={topK} />}

        {showEmpty && (
          <div className="text-center text-gray-500 py-20">
            No results for {described ? <span className="text-gray-400">{described}</span> : 'that query'}.
          </div>
        )}

        {!triggered && (
          <div className="mx-auto max-w-2xl py-16 text-center">
            <p className="mb-2 text-2xl font-semibold text-gray-200">
              Search 5,000 photos by describing them
            </p>
            <p className="text-sm text-gray-400">
              Type a description, paste an image URL, or upload a photo. Nothing you
              search with is added to the index.
            </p>

            <p className="mt-10 mb-3 text-xs uppercase tracking-wide text-gray-400">
              Try one
            </p>
            <div className="flex flex-wrap justify-center gap-2">
              {EXAMPLE_QUERIES.map(({ query, note }) => (
                <button
                  key={query}
                  type="button"
                  onClick={() => handleTextSearch(query)}
                  title={note}
                  className="rounded-full border border-gray-700 bg-gray-900 px-3.5 py-1.5
                             text-sm text-gray-300 transition-colors
                             hover:border-primary-500 hover:text-white
                             focus-visible:outline-none focus-visible:ring-2
                             focus-visible:ring-primary-400"
                >
                  {query}
                </button>
              ))}
            </div>

            <p className="mt-8 text-xs leading-relaxed text-gray-400">
              Single nouns are what it does best: 86% of the top 10 are correct. Two
              things at once drops to 15%, and the last two examples show that.
            </p>
          </div>
        )}

        {hasResults && !isLoading && scoreBand && (
          <p className="mb-3 text-xs leading-relaxed text-gray-400">
            The number on each card is a cosine similarity, not a percentage.{' '}
            {searchMode === MODES.TEXT
              ? 'Text matches span a narrow band whatever the query'
              : `Image matches are scored in the ${
                  stats?.image_query_space === 'dinov2' ? 'DINOv2' : 'CLIP'
                } space, which is a different quantity from a text score`}
            {' '}— measured here as {scoreBand.floor.toFixed(2)} to{' '}
            {scoreBand.ceiling.toFixed(2)}. The bar shows where the score falls inside
            that range, not how confident the model is.
          </p>
        )}

        {hasResults && !isLoading && (
          <ResultsGrid
            results={searchResults.results}
            query={heatmapQueryFor({ mode: searchMode, textQuery })}
            scoreScale={scoreScale}
            onOpenPreview={handleOpenPreview}
            onOpenHeatmap={handleOpenPreview}
            onSimilarSearch={handleSimilarSearch}
          />
        )}
      </main>

      {previewTarget && (
        <ImagePreviewModal
          target={previewTarget}
          stats={stats}
          onSimilarSearch={handleSimilarFromPreview}
          onClose={() => setPreviewTarget(null)}
        />
      )}
    </div>
  )
}
