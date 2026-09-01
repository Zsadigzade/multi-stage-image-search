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
} from './lib/search'
import SearchBar from './components/SearchBar'
import ResultsGrid from './components/ResultsGrid'
import SkeletonGrid from './components/SkeletonGrid'
import PipelineStats from './components/PipelineStats'
import ImagePreviewModal from './components/ImagePreviewModal'
import { BarChart2, AlertTriangle, Type, Upload, Link2, Images } from 'lucide-react'

// Result counts the user can pick. The maximum is 50 because stage 1 only fetches
// 50 candidates, and the API refuses anything bigger.
const RESULT_COUNTS = [10, 24, 50]

// Names and icons for the search modes. The app used to switch from text to image
// search without saying so, which was confusing when a pasted link ended in .jpg.
const MODE_LABELS = {
  [MODES.TEXT]: { label: 'text query', Icon: Type },
  [MODES.UPLOAD]: { label: 'uploaded image', Icon: Upload },
  [MODES.URL]: { label: 'image URL', Icon: Link2 },
  [MODES.SIMILAR]: { label: 'similar to result', Icon: Images },
}

export default function App() {
  // Search state
  const [textQuery, setTextQuery] = useState('')
  const [imageFile, setImageFile] = useState(null)
  const [imageUrl, setImageUrl] = useState(null)
  const [similarToId, setSimilarToId] = useState(null)
  const [previewUrl, setPreviewUrl] = useState(null)
  const [searchMode, setSearchMode] = useState(MODES.TEXT)
  const [triggered, setTriggered] = useState(false)
  const [topK, setTopK] = useState(24)

  // The text that was detected as a URL, kept so the user can undo the switch.
  // Null when the mode was chosen on purpose.
  const [autoSwitchedFrom, setAutoSwitchedFrom] = useState(null)

  // Preview popup state. One modal serves both the plain preview and the
  // heatmap view, so a click on a result and a click on Heatmap cannot end up
  // stacking two overlays on top of each other.
  const [previewTarget, setPreviewTarget] = useState(null)

  // Stats shown in the footer
  const { data: stats } = useQuery({
    queryKey: ['stats'],
    queryFn: getStats,
    refetchInterval: 30_000,
  })

  // The search query itself
  const searchState = { mode: searchMode, textQuery, imageFile, imageUrl, similarToId, topK }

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
          return searchSimilar(similarToId, topK)
        case MODES.URL:
          return searchImageUrl(imageUrl, topK)
        case MODES.UPLOAD:
          return searchImage(imageFile, topK)
        default:
          return searchText(textQuery, topK)
      }
    },
    enabled: triggered && canSearch(searchState),
    staleTime: 1000 * 60,
    retry: false,
  })

  // Event handlers
  const resetQueryInputs = useCallback(() => {
    setImageFile(null)
    setImageUrl(null)
    setSimilarToId(null)
    setAutoSwitchedFrom(null)
  }, [])

  const handleTextSearch = useCallback((query) => {
    const trimmed = query.trim()

    // A pasted image link becomes an image search. The chip under the box says so
    // and lets the user go back to text search.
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
    // Ask the server for neighbours of an image it already has. The old version
    // downloaded the image into the browser and uploaded it straight back.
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
      // Rank is the position in this result list, not a property of the image.
      rank: typeof index === 'number' ? index + 1 : undefined,
      total: searchResults?.results?.length,
      retrievalScore: result.retrieval_score,
      rerankScore: result.rerank_score,
      // Null in every mode except text search. There are no words to work with,
      // and a filename would give an overlay that means nothing.
      query: heatmapQueryFor({ mode: searchMode, textQuery }),
    })
  }, [searchMode, textQuery, searchResults])

  // Starting a similar search from inside the preview also closes it, otherwise
  // the modal stays open over results it no longer describes.
  const handleSimilarFromPreview = useCallback((imageId) => {
    const result = searchResults?.results?.find((r) => r.image_id === imageId)
    if (!result) return
    setPreviewTarget(null)
    handleSimilarSearch(result)
  }, [searchResults, handleSimilarSearch])

  // Values worked out from the state above
  const hasResults = searchResults?.results?.length > 0
  const showEmpty = triggered && !isLoading && !isError && !hasResults
  const mode = MODE_LABELS[searchMode]
  const described = describeQuery(searchState)
  const failure = isError ? describeError(error) : null

  return (
    <div className="min-h-screen flex flex-col">
      {/* Header */}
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

      {/* Main */}
      <main className="flex-1 max-w-6xl mx-auto w-full px-4 py-6">
        {/* Which mode is running, and what it is searching for. */}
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

        {/* Stage timings, and the result-count picker. */}
        {searchResults && !isLoading && (
          <PipelineStats
            results={searchResults}
            topK={topK}
            counts={RESULT_COUNTS}
            onTopKChange={setTopK}
          />
        )}

        {/* Error */}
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

        {/* Loading */}
        {isLoading && <SkeletonGrid count={topK} />}

        {/* Empty */}
        {showEmpty && (
          <div className="text-center text-gray-500 py-20">
            No results for {described ? <span className="text-gray-400">{described}</span> : 'that query'}.
          </div>
        )}

        {/* Landing */}
        {!triggered && (
          <div className="text-center py-20 text-gray-600">
            <p className="text-2xl font-semibold text-gray-400 mb-2">
              Search your image gallery
            </p>
            <p className="text-sm">
              Type a description, paste an image URL, or upload a photo.
            </p>
          </div>
        )}

        {/* Results */}
        {hasResults && !isLoading && (
          <ResultsGrid
            results={searchResults.results}
            query={heatmapQueryFor({ mode: searchMode, textQuery })}
            onOpenPreview={handleOpenPreview}
            onOpenHeatmap={handleOpenPreview}
            onSimilarSearch={handleSimilarSearch}
          />
        )}
      </main>

      {/* Preview / heatmap modal */}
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
