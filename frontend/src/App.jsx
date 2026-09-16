import { useState, useCallback } from "react";
import { useQuery } from "@tanstack/react-query";
import {
  getStats,
  modelStatusSnapshot,
  subscribeModelStatus,
} from "./services/api";
import ModelStatus from "./components/ModelStatus";
import {
  MODES,
  describeError,
  describeQuery,
  heatmapQueryFor,
  scaleModeFor,
  splitQueryTerms,
} from "./lib/retrieval";
import useImageRetrieval from "./hooks/useImageRetrieval";
import { RESULT_COUNTS, POOL_SIZES } from "./constants";
import SearchBar from "./components/SearchBar";
import ResultsGrid from "./components/ResultsGrid";
import SkeletonGrid from "./components/SkeletonGrid";
import PipelineStats from "./components/PipelineStats";
import QueryBreakdown from "./components/QueryBreakdown";
import ImagePreviewModal from "./components/ImagePreviewModal";
import ModeChip from "./components/ModeChip";
import ErrorCard from "./components/ErrorCard";
import EmptyState from "./components/EmptyState";
import ScoreNote from "./components/ScoreNote";
import { Split } from "lucide-react";

const IMAGE_SPACE_LABELS = { dinov2: "DINOv2" };

function retrievalModelFor(mode, stats) {
  if (mode === MODES.TEXT) return stats?.retrieval_model ?? null;
  return stats?.image_query_model ?? null;
}

export default function App() {
  const search = useImageRetrieval();
  const [previewTarget, setPreviewTarget] = useState(null);

  const { data: stats } = useQuery({
    queryKey: ["stats"],
    queryFn: getStats,
    refetchInterval: 30_000,
  });

  const { retrievalMode, textQuery, results, isLoading, isError } = search;

  const openPreview = useCallback(
    (result, index) => {
      setPreviewTarget({
        imageId: result.image_id,
        filename: result.filename,
        thumbnailUrl: result.thumbnail_url,
        fullUrl: result.full_url,
        rank: typeof index === "number" ? index + 1 : undefined,
        total: results?.results?.length,
        retrievalScore: result.retrieval_score,
        rerankScore: result.rerank_score,
        query: heatmapQueryFor({ mode: retrievalMode, textQuery }),
        queryRef: results?.query_ref ?? null,
      });
    },
    [retrievalMode, textQuery, results],
  );

  const similarFromPreview = useCallback(
    (imageId) => {
      const result = results?.results?.find((r) => r.image_id === imageId);
      if (!result) return;
      setPreviewTarget(null);
      search.retrieveBySimilarity(result);
    },
    [results, search],
  );

  const hasResults = results?.results?.length > 0;
  const showEmpty = search.triggered && !isLoading && !isError && !hasResults;

  const scoreScale = {
    anchors: stats?.score_anchors ?? null,
    mode: retrievalMode,
  };
  const scoreBand = stats?.score_anchors?.[scaleModeFor(retrievalMode)] ?? null;
  const imageSpaceLabel =
    IMAGE_SPACE_LABELS[stats?.image_query_space] ?? "the image";

  const breakdownTerms =
    retrievalMode === MODES.TEXT ? splitQueryTerms(textQuery) : [];
  const described = describeQuery(search.retrievalState);
  const failure = isError ? describeError(search.error) : null;

  return (
    <div className="min-h-screen flex flex-col">
      <header className="sticky top-0 z-30 bg-ink-950/95 backdrop-blur border-b border-ink-800 px-4 py-3">
        <div className="max-w-6xl mx-auto flex items-center gap-5">
          <span className="flex-shrink-0 text-sm font-medium tracking-tight text-paper">
            image retrieval
          </span>

          <div className="min-w-0 flex-1 max-w-2xl">
            <SearchBar
              value={textQuery}
              onTextSearch={search.retrieveByText}
              onImageSearch={search.retrieveByUpload}
              onClear={search.clear}
              imagePreviewUrl={search.previewUrl}
              isLoading={isLoading}
            />
          </div>

          {stats && (
            <span className="hidden sm:block flex-shrink-0 measure text-micro text-graphite-500">
              {stats.indexed_images?.toLocaleString()} frames
            </span>
          )}
        </div>
      </header>

      <ModelStatus
        subscribe={subscribeModelStatus}
        getSnapshot={modelStatusSnapshot}
      />

      <main className="flex-1 max-w-6xl mx-auto w-full px-4 py-6">
        {search.triggered && (
          <ModeChip
            mode={retrievalMode}
            described={described}
            autoSwitchedFrom={search.autoSwitchedFrom}
            onSearchAsText={search.retrieveAsTextInstead}
          />
        )}

        {hasResults && !isLoading && (
          <div className="mb-4 flex flex-wrap items-end justify-between gap-3">
            <div>
              <p className="text-micro uppercase tracking-wide text-graphite-500">
                Search results
              </p>
              <h1 className="mt-1 text-lg font-medium text-paper">
                {results.results.length} matches for{" "}
                <span className="text-graphite-300">{described}</span>
              </h1>
            </div>
            <button
              type="button"
              onClick={search.clear}
              className="btn-ghost text-xs"
            >
              New search
            </button>
          </div>
        )}

        {results && !isLoading && (
          <PipelineStats
            results={results}
            retrievalModel={retrievalModelFor(retrievalMode, stats)}
            topK={search.topK}
            counts={RESULT_COUNTS}
            onTopKChange={search.setTopK}
            pool={search.pool}
            pools={POOL_SIZES}
            onPoolChange={search.setPool}
          >
            {scoreBand && (
              <ScoreNote
                mode={retrievalMode}
                band={scoreBand}
                imageSpaceLabel={imageSpaceLabel}
              />
            )}
          </PipelineStats>
        )}

        {hasResults &&
          !isLoading &&
          breakdownTerms.length > 1 &&
          !search.showBreakdown && (
            <button
              type="button"
              onClick={() => search.setShowBreakdown(true)}
              data-testid="breakdown-button"
              className="mb-5 -ml-2 flex items-center gap-1.5 rounded px-2 py-1.5 text-xs
                       text-graphite-400 hover:bg-ink-900 hover:text-paper
                       transition-colors duration-150"
            >
              <Split size={13} />
              Search each term on its own ({breakdownTerms.join(", ")})
            </button>
          )}
        {hasResults && search.showBreakdown && breakdownTerms.length > 1 && (
          <QueryBreakdown
            terms={breakdownTerms}
            onClose={() => search.setShowBreakdown(false)}
          />
        )}

        {failure && <ErrorCard failure={failure} />}

        {isLoading && <SkeletonGrid count={search.topK} />}

        {showEmpty && (
          <div className="py-20 text-center text-sm text-graphite-400">
            Nothing matched{" "}
            {described ? (
              <span className="text-graphite-300">{described}</span>
            ) : (
              "that query"
            )}
            . Try a single noun, which is what it handles best.
          </div>
        )}

        {!search.triggered && (
          <EmptyState onPickExample={search.retrieveByText} />
        )}

        {hasResults && !isLoading && (
          <ResultsGrid
            results={results.results}
            query={heatmapQueryFor({ mode: retrievalMode, textQuery })}
            scoreScale={scoreScale}
            onOpenPreview={openPreview}
            onOpenHeatmap={openPreview}
            onSimilarSearch={search.retrieveBySimilarity}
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
  );
}
