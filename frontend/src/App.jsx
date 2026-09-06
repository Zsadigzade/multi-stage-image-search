import { useState, useCallback } from 'react'
import { useQuery } from '@tanstack/react-query'
import { getStats } from './services/api'
import { MODES, describeError, describeQuery, heatmapQueryFor, scaleModeFor, splitQueryTerms } from './lib/search'
import useImageSearch from './hooks/useImageSearch'
import { RESULT_COUNTS, POOL_SIZES } from './constants'
import SearchBar from './components/SearchBar'
import ResultsGrid from './components/ResultsGrid'
import SkeletonGrid from './components/SkeletonGrid'
import PipelineStats from './components/PipelineStats'
import QueryBreakdown from './components/QueryBreakdown'
import ImagePreviewModal from './components/ImagePreviewModal'
import ModeChip from './components/ModeChip'
import ErrorCard from './components/ErrorCard'
import EmptyState from './components/EmptyState'
import ScoreNote from './components/ScoreNote'
import { BarChart2, Split } from 'lucide-react'

const IMAGE_SPACE_LABELS = { dinov2: 'DINOv2' }

function retrievalModelFor(mode, stats) {
  if (mode === MODES.TEXT) return stats?.retrieval_model ?? null
  return stats?.image_query_model ?? null
}

export default function App() {
  const search = useImageSearch()
  const [previewTarget, setPreviewTarget] = useState(null)

  const { data: stats } = useQuery({
    queryKey: ['stats'],
    queryFn: getStats,
    refetchInterval: 30_000,
  })

  const { searchMode, textQuery, results, isLoading, isError } = search

  const openPreview = useCallback((result, index) => {
    setPreviewTarget({
      imageId: result.image_id,
      filename: result.filename,
      thumbnailUrl: result.thumbnail_url,
      fullUrl: result.full_url,
      rank: typeof index === 'number' ? index + 1 : undefined,
      total: results?.results?.length,
      retrievalScore: result.retrieval_score,
      rerankScore: result.rerank_score,
      query: heatmapQueryFor({ mode: searchMode, textQuery }),
      queryRef: results?.query_ref ?? null,
    })
  }, [searchMode, textQuery, results])

  const similarFromPreview = useCallback((imageId) => {
    const result = results?.results?.find((r) => r.image_id === imageId)
    if (!result) return
    setPreviewTarget(null)
    search.searchBySimilarity(result)
  }, [results, search])

  const hasResults = results?.results?.length > 0
  const showEmpty = search.triggered && !isLoading && !isError && !hasResults

  const scoreScale = { anchors: stats?.score_anchors ?? null, mode: searchMode }
  const scoreBand = stats?.score_anchors?.[scaleModeFor(searchMode)] ?? null
  const imageSpaceLabel = IMAGE_SPACE_LABELS[stats?.image_query_space] ?? 'the image'

  const breakdownTerms = searchMode === MODES.TEXT ? splitQueryTerms(textQuery) : []
  const described = describeQuery(search.searchState)
  const failure = isError ? describeError(search.error) : null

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
              onTextSearch={search.searchByText}
              onImageSearch={search.searchByUpload}
              onClear={search.clear}
              imagePreviewUrl={search.previewUrl}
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
        {search.triggered && (
          <ModeChip
            mode={searchMode}
            described={described}
            autoSwitchedFrom={search.autoSwitchedFrom}
            onSearchAsText={search.searchAsTextInstead}
          />
        )}

        {results && !isLoading && (
          <PipelineStats
            results={results}
            retrievalModel={retrievalModelFor(searchMode, stats)}
            topK={search.topK}
            counts={RESULT_COUNTS}
            onTopKChange={search.setTopK}
            pool={search.pool}
            pools={POOL_SIZES}
            onPoolChange={search.setPool}
          />
        )}

        {hasResults && !isLoading && breakdownTerms.length > 1 && !search.showBreakdown && (
          <button
            type="button"
            onClick={() => search.setShowBreakdown(true)}
            data-testid="breakdown-button"
            className="mb-4 flex items-center gap-1.5 text-xs text-gray-400
                       hover:text-primary-300 transition-colors"
          >
            <Split size={13} />
            Search each term on its own ({breakdownTerms.join(', ')})
          </button>
        )}
        {hasResults && search.showBreakdown && breakdownTerms.length > 1 && (
          <QueryBreakdown terms={breakdownTerms} onClose={() => search.setShowBreakdown(false)} />
        )}

        {failure && <ErrorCard failure={failure} />}

        {isLoading && <SkeletonGrid count={search.topK} />}

        {showEmpty && (
          <div className="text-center text-gray-500 py-20">
            No results for {described ? <span className="text-gray-400">{described}</span> : 'that query'}.
          </div>
        )}

        {!search.triggered && <EmptyState onPickExample={search.searchByText} />}

        {hasResults && !isLoading && scoreBand && (
          <ScoreNote mode={searchMode} band={scoreBand} imageSpaceLabel={imageSpaceLabel} />
        )}

        {hasResults && !isLoading && (
          <ResultsGrid
            results={results.results}
            query={heatmapQueryFor({ mode: searchMode, textQuery })}
            scoreScale={scoreScale}
            onOpenPreview={openPreview}
            onOpenHeatmap={openPreview}
            onSimilarSearch={search.searchBySimilarity}
          />
        )}
      </main>

      {previewTarget && (
        <ImagePreviewModal
          target={previewTarget}
          stats={stats}
          onSimilarSearch={similarFromPreview}
          onClose={() => setPreviewTarget(null)}
        />
      )}
    </div>
  )
}
