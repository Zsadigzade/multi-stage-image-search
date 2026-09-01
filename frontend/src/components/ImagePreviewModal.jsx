import { useEffect, useCallback } from 'react'
import { useQuery } from '@tanstack/react-query'
import { X, Loader2, ToggleLeft, ToggleRight, AlertCircle, Images, ExternalLink } from 'lucide-react'
import { getHeatmap } from '../services/api'
import { useState } from 'react'
import clsx from 'clsx'

// One labelled row in the details panel. Values are selectable, because the
// first thing anyone does with an image id is paste it somewhere else.
function DetailRow({ label, children, mono = false }) {
  return (
    <div className="flex items-baseline justify-between gap-3 py-1.5">
      <dt className="text-[11px] uppercase tracking-wide text-gray-600 flex-shrink-0">{label}</dt>
      <dd className={clsx('text-xs text-gray-300 text-right break-all', mono && 'font-mono')}>
        {children}
      </dd>
    </div>
  )
}

export default function ImagePreviewModal({ target, stats, onSimilarSearch, onClose }) {
  const method = stats?.heatmap
  const [showHeatmap, setShowHeatmap] = useState(true)
  const [naturalSize, setNaturalSize] = useState(null)

  // Load the heatmap when the popup opens, but only for a text search.
  const canFetchHeatmap = Boolean(target.query)

  const {
    data: heatmapData,
    isLoading,
    isError,
  } = useQuery({
    queryKey: ['heatmap', target.imageId, target.query],
    queryFn: () => getHeatmap(target.imageId, target.query),
    enabled: canFetchHeatmap,
    staleTime: 1000 * 60 * 10,
  })

  // Escape closes the popup.
  const handleKeyDown = useCallback(
    (e) => { if (e.key === 'Escape') onClose() },
    [onClose]
  )
  useEffect(() => {
    document.addEventListener('keydown', handleKeyDown)
    return () => document.removeEventListener('keydown', handleKeyDown)
  }, [handleKeyDown])

  // Stop the page behind from scrolling.
  useEffect(() => {
    document.body.style.overflow = 'hidden'
    return () => { document.body.style.overflow = '' }
  }, [])

  const heatmapSrc = heatmapData?.heatmap_base64
    ? `data:image/jpeg;base64,${heatmapData.heatmap_base64}`
    : null

  // Whether the map pointed at anything. Undefined on an older response, which is
  // treated as "no claim either way" rather than as a failure.
  const localised = heatmapData?.localised
  const localisation = method?.localisation

  const displaySrc = showHeatmap && heatmapSrc
    ? heatmapSrc
    : target.fullUrl || target.thumbnailUrl

  const hasScores =
    typeof target.retrievalScore === 'number' && typeof target.rerankScore === 'number'
  const retrieval = hasScores ? target.retrievalScore.toFixed(4) : null
  const rerank = hasScores ? target.rerankScore.toFixed(4) : null
  // Compared as the strings that are actually displayed, so the note can never
  // contradict the two numbers next to it because of float noise.
  const stage2Unchanged = hasScores && retrieval === rerank

  return (
    /* Backdrop */
    <div
      className="fixed inset-0 z-50 bg-black/80 backdrop-blur-sm flex items-center justify-center p-4 animate-fade-in"
      onClick={onClose}
    >
      {/* Panel. Only thumbnails are shipped (data/images is empty by design), so
          the picture is at most 256 px and a wider panel is mostly empty space. */}
      <div
        className="card max-w-4xl w-full max-h-[90vh] flex flex-col animate-slide-up"
        onClick={(e) => e.stopPropagation()}
      >
        {/* Header */}
        <div className="flex items-center justify-between px-4 py-3 border-b border-gray-800">
          <div className="flex flex-col min-w-0">
            <span className="text-sm font-medium text-gray-200 truncate">
              {target.filename}
            </span>
            {target.query && (
              <span className="text-xs text-gray-500 truncate">
                Query: &quot;{target.query}&quot;
              </span>
            )}
          </div>

          <div className="flex items-center gap-2 ml-4">
            {/* Toggle heatmap / original */}
            {canFetchHeatmap && heatmapSrc && (
              <button
                onClick={() => setShowHeatmap((v) => !v)}
                className="flex items-center gap-1.5 btn-ghost text-xs"
              >
                {showHeatmap
                  ? <ToggleRight size={16} className="text-primary-400" />
                  : <ToggleLeft size={16} />
                }
                {showHeatmap ? 'Heatmap on' : 'Heatmap off'}
              </button>
            )}

            <button
              onClick={onClose}
              className="p-1.5 rounded-lg hover:bg-gray-800 text-gray-500 hover:text-white transition-colors"
              aria-label="Close"
            >
              <X size={16} />
            </button>
          </div>
        </div>

        {/* Body: the picture, and the details beside it. Stacks on narrow
            screens so the panel stays usable on a phone. */}
        <div className="flex-1 flex flex-col md:flex-row min-h-0 overflow-y-auto md:overflow-hidden">

        {/* Image area */}
        <div className="relative flex-1 overflow-hidden flex items-center justify-center bg-gray-950 min-h-0">
          {/* Loading overlay */}
          {isLoading && canFetchHeatmap && (
            <div className="absolute inset-0 flex items-center justify-center bg-gray-950/70 z-10">
              <Loader2 size={32} className="text-primary-400 animate-spin" />
            </div>
          )}

          {/* Error */}
          {isError && (
            <div className="absolute bottom-4 left-1/2 -translate-x-1/2 flex items-center gap-1.5 text-xs text-amber-400 bg-amber-900/30 px-3 py-1.5 rounded-lg z-10">
              <AlertCircle size={12} />
              Could not generate heatmap
            </div>
          )}

          {/* No query warning */}
          {!canFetchHeatmap && (
            <div className="absolute bottom-4 left-1/2 -translate-x-1/2 text-xs text-gray-500 bg-gray-900 px-3 py-1.5 rounded-lg z-10">
              Heatmap not available for image queries
            </div>
          )}

          <img
            src={displaySrc}
            alt={target.filename}
            onLoad={(e) =>
              setNaturalSize({
                w: e.currentTarget.naturalWidth,
                h: e.currentTarget.naturalHeight,
              })
            }
            className={clsx(
              'max-w-full max-h-[70vh] object-contain transition-opacity duration-300',
              isLoading && canFetchHeatmap ? 'opacity-30' : 'opacity-100'
            )}
          />
        </div>

        {/* Details */}
        <aside
          className="md:w-72 flex-shrink-0 border-t md:border-t-0 md:border-l border-gray-800
                     px-4 py-3 md:overflow-y-auto"
          data-testid="preview-details"
        >
          <dl className="divide-y divide-gray-800/70">
            {typeof target.rank === 'number' && typeof target.total === 'number' && (
              <DetailRow label="Rank">
                <span className="text-gray-100 font-medium">
                  #{target.rank} of {target.total}
                </span>
              </DetailRow>
            )}

            <DetailRow label="Image ID" mono>{target.imageId}</DetailRow>
            <DetailRow label="File" mono>{target.filename}</DetailRow>

            {naturalSize && (
              <DetailRow label="Displayed">
                {naturalSize.w} × {naturalSize.h}
              </DetailRow>
            )}

            {target.query && <DetailRow label="Query">&quot;{target.query}&quot;</DetailRow>}

            {hasScores && (
              <>
                <DetailRow label="Stage 1 · retrieval" mono>{retrieval}</DetailRow>
                <DetailRow label="Stage 2 · re-score" mono>{rerank}</DetailRow>
              </>
            )}
          </dl>

          {/* Stage 2 re-scores in the same embedding space stage 1 already
              ranked, so on this corpus it almost never changes anything. Saying
              so where the two identical numbers appear is more honest than
              printing them twice and letting the reader assume work happened. */}
          {stage2Unchanged && (
            <p
              className="mt-3 text-[11px] leading-relaxed text-gray-500 bg-gray-900/60
                         border border-gray-800 rounded-lg px-2.5 py-2"
              data-testid="stage2-unchanged"
            >
              Stage 2 left this score unchanged. It re-scores stage 1&apos;s candidates with
              exact cosine in the same embedding space, so it only reorders near-ties the
              index got wrong.
            </p>
          )}

          <div className="mt-4 flex flex-col gap-2">
            {onSimilarSearch && (
              <button
                onClick={() => onSimilarSearch(target.imageId)}
                className="btn btn-primary w-full flex items-center justify-center gap-1.5 text-xs"
              >
                <Images size={13} />
                Find similar
              </button>
            )}
            <a
              href={target.fullUrl || target.thumbnailUrl}
              target="_blank"
              rel="noreferrer"
              className="btn w-full flex items-center justify-center gap-1.5 text-xs"
            >
              <ExternalLink size={13} />
              Open original
            </a>
          </div>
        </aside>

        </div>

        {/* Footer explanation.
            The method is read from /api/stats rather than written here: the
            depth fraction and the patch grid live in the encoder, and a
            hardcoded caption would keep asserting a number after someone
            retuned it. A caption that names a method is a claim. */}
        {showHeatmap && heatmapSrc && (
          <div
            className="px-4 py-2.5 border-t border-gray-800 text-xs text-gray-500 space-y-1"
            data-testid="heatmap-method"
          >
            {localised === false ? (
              /* No overlay was drawn. A query that matches no part of an image
                 produces a saliency map with nothing positive in it, and
                 normalising that used to paint the least-negative patch red and
                 return a confident, inverted picture. Saying so is the answer. */
              <p data-testid="heatmap-not-localised" className="text-amber-500/80">
                {heatmapData?.reason}
              </p>
            ) : (
              <p>
                Warmer colours mark the regions that pushed this image&apos;s similarity to
                your query up. The overlay is conditioned on the query text, so the same
                image produces a different map for a different query. It covers only the
                square crop CLIP was given, so the dimmed bands were never an input.
              </p>
            )}
            {method && (
              <p className="font-mono text-[11px] text-gray-600">
                {method.method} at {Math.round((method.depth_fraction ?? 0) * 100)}% of ViT
                depth · {method.patch_grid?.[0]}×{method.patch_grid?.[1]} patch grid, upscaled
                {stats?.retrieval_model ? ` · ${stats.retrieval_model}` : ''}
              </p>
            )}
            {/* How often this map lands on the queried object, against the chance
                of a random patch doing the same. The two are useless apart: 17.5%
                on small objects is eleven times chance, and 80.5% on large ones is
                only 1.6 times chance. */}
            {localisation && (
              <p className="text-[11px] text-gray-600" data-testid="heatmap-localisation">
                Measured on 1200 COCO objects:{' '}
                {['small', 'medium', 'large']
                  .filter((name) => localisation.strata?.[name])
                  .map((name) => {
                    const row = localisation.strata[name]
                    return `${name} ${(row.hit_rate * 100).toFixed(0)}% vs ${(
                      row.control * 100
                    ).toFixed(1)}% chance`
                  })
                  .join(' · ')}
              </p>
            )}
          </div>
        )}
      </div>
    </div>
  )
}
