import { useState, useCallback } from 'react'
import { useQuery } from '@tanstack/react-query'
import { searchText, searchImage, getStats } from './services/api'
import { searchImageUrl } from './services/api'
import SearchBar from './components/SearchBar'
import ResultsGrid from './components/ResultsGrid'
import HeatmapModal from './components/HeatmapModal'
import { BarChart2 } from 'lucide-react'
import clsx from 'clsx'

// Offered result counts. Capped at 50 because stage 1 retrieves 50 candidates
// and stage 2 can only order what it was given; the API rejects anything higher.
const RESULT_COUNTS = [10, 24, 50]

export default function App() {
  // --- Search state ---
  const [textQuery, setTextQuery] = useState('')
  const [imageFile, setImageFile] = useState(null)
  const [imagePreviewUrl, setImagePreviewUrl] = useState(null)
  const [searchMode, setSearchMode] = useState('text')   // 'text' | 'image'
  const [triggered, setTriggered] = useState(false)
  const [topK, setTopK] = useState(24)

  // --- Heatmap modal state ---
  const [heatmapTarget, setHeatmapTarget] = useState(null)
  // { imageId, filename, thumbnailUrl, query }

  // --- Stats ---
  const { data: stats } = useQuery({
    queryKey: ['stats'],
    queryFn: getStats,
    refetchInterval: 30_000,
  })

  // --- Search query ---
  const searchQueryKey = searchMode === 'text'
    ? ['search', 'text', textQuery, topK]
    : imageFile
    ? ['search', 'image', imageFile?.name, topK]
    : ['search', 'image', imagePreviewUrl, topK]

  const {
    data: searchResults,
    isLoading,
    isError,
    error,
  } = useQuery({
    queryKey: searchQueryKey,
    queryFn: () =>
      searchMode === 'text'
        ? searchText(textQuery, topK)
        : (imageFile
            ? searchImage(imageFile, topK)
            : searchImageUrl(imagePreviewUrl, topK)),
    enabled: triggered && (
      searchMode === 'text' ? textQuery.trim().length > 0 : imageFile != null
    ),
    staleTime: 1000 * 60,
  })

  // --- Handlers ---
  const handleTextSearch = useCallback((query) => {
    // If user pasted an image URL, treat as image search
    const isImageUrl = /https?:\/\/.+\.(jpg|jpeg|png|webp|bmp|gif)(\?.*)?$/i.test(query.trim())
    if (isImageUrl) {
      setImagePreviewUrl(query.trim())
      setImageFile(null)
      setSearchMode('image')
      setTriggered(true)
      setTextQuery('')
      return
    }

    setTextQuery(query)
    setSearchMode('text')
    setTriggered(true)
  }, [])

  const handleImageSearch = useCallback((file, previewUrl) => {
    setImageFile(file)
    setImagePreviewUrl(previewUrl)
    setSearchMode('image')
    setTriggered(true)
    setTextQuery('')
  }, [])

  const handleClear = useCallback(() => {
    setTextQuery('')
    setImageFile(null)
    setImagePreviewUrl(null)
    setTriggered(false)
  }, [])

  const handleOpenHeatmap = useCallback((result) => {
    // Store the actual query that was used (text or image filename)
    const queryForHeatmap = searchMode === 'text' 
      ? textQuery 
      : (imageFile?.name || 'image-query')
    
    setHeatmapTarget({
      imageId: result.image_id,
      filename: result.filename,
      thumbnailUrl: result.thumbnail_url,
      fullUrl: result.full_url,
      query: queryForHeatmap,
    })
  }, [textQuery, searchMode, imageFile?.name])

  const handleSimilarSearch = useCallback(async (result) => {
    // Load the image from its URL and use it as an image query
    try {
      const res = await fetch(result.full_url)
      const blob = await res.blob()
      const file = new File([blob], result.filename, { type: blob.type })
      const previewUrl = URL.createObjectURL(blob)
      handleImageSearch(file, previewUrl)
    } catch {
      // Fallback: do a text search with the filename (stripped of extension)
      handleTextSearch(result.filename.replace(/\.[^.]+$/, '').replace(/[-_]/g, ' '))
    }
  }, [handleImageSearch, handleTextSearch])

  // --- Derived ---
  const hasResults = searchResults?.results?.length > 0
  const showEmpty = triggered && !isLoading && !isError && !hasResults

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
              imagePreviewUrl={imagePreviewUrl}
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
        {/* Timing info */}
        {searchResults && (
          <div className="flex flex-wrap gap-3 mb-4 text-xs text-gray-500 font-mono">
            <span>
              {searchResults.results?.length} results
              {searchResults.total_candidates
                ? ` from ${searchResults.total_candidates} candidates`
                : ''}
            </span>
            <span>retrieval {searchResults.retrieval_ms}ms</span>
            <span>rerank {searchResults.rerank_ms}ms</span>
            <span className="text-gray-400 font-semibold">
              total {searchResults.total_ms}ms
            </span>

            {/* Result count. Lives with the counts rather than in the header:
                it is a property of the results, and it only means anything
                once there are some. Changing it is part of the query key, so
                the refetch happens on its own. */}
            <label className="ml-auto flex items-center gap-1.5 font-sans">
              <span>show</span>
              <select
                value={topK}
                onChange={(e) => setTopK(Number(e.target.value))}
                className="bg-gray-800 border border-gray-700 rounded px-1.5 py-0.5
                           text-gray-300 font-mono focus:outline-none
                           focus:border-gray-500 cursor-pointer"
                aria-label="Number of results to show"
              >
                {RESULT_COUNTS.map((n) => (
                  <option key={n} value={n}>{n}</option>
                ))}
              </select>
            </label>
          </div>
        )}

        {/* Error */}
        {isError && (
          <div className="card p-6 text-center text-red-400">
            {error?.response?.data?.detail || 'Search failed. Is the backend running?'}
          </div>
        )}

        {/* Empty */}
        {showEmpty && (
          <div className="text-center text-gray-500 py-20">
            No results found for &quot;{textQuery}&quot;
          </div>
        )}

        {/* Landing */}
        {!triggered && (
          <div className="text-center py-20 text-gray-600">
            <p className="text-2xl font-semibold text-gray-400 mb-2">
              Search your image gallery
            </p>
            <p className="text-sm">
              Type a description or upload a photo to find similar images.
            </p>
          </div>
        )}

        {/* Results */}
        {hasResults && (
          <ResultsGrid
            results={searchResults.results}
            query={searchMode === 'text' ? textQuery : (imageFile?.name || 'image')}
            onOpenHeatmap={handleOpenHeatmap}
            onSimilarSearch={handleSimilarSearch}
          />
        )}
      </main>

      {/* Heatmap Modal */}
      {heatmapTarget && (
        <HeatmapModal
          target={heatmapTarget}
          onClose={() => setHeatmapTarget(null)}
        />
      )}
    </div>
  )
}
