import { useEffect, useCallback } from 'react'
import { useQuery } from '@tanstack/react-query'
import { X, Loader2, ToggleLeft, ToggleRight, AlertCircle } from 'lucide-react'
import { getHeatmap } from '../services/api'
import { useState } from 'react'
import clsx from 'clsx'

export default function HeatmapModal({ target, stats, onClose }) {
  const method = stats?.heatmap
  const [showHeatmap, setShowHeatmap] = useState(true)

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

  const displaySrc = showHeatmap && heatmapSrc
    ? heatmapSrc
    : target.fullUrl || target.thumbnailUrl

  return (
    /* Backdrop */
    <div
      className="fixed inset-0 z-50 bg-black/80 backdrop-blur-sm flex items-center justify-center p-4 animate-fade-in"
      onClick={onClose}
    >
      {/* Panel */}
      <div
        className="card max-w-3xl w-full max-h-[90vh] flex flex-col animate-slide-up"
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
            className={clsx(
              'max-w-full max-h-[70vh] object-contain transition-opacity duration-300',
              isLoading && canFetchHeatmap ? 'opacity-30' : 'opacity-100'
            )}
          />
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
            <p>
              Warmer colours mark the regions that pushed this image&apos;s similarity to
              your query up. The overlay is conditioned on the query text, so the same
              image produces a different map for a different query.
            </p>
            {method && (
              <p className="font-mono text-[11px] text-gray-600">
                {method.method} at {Math.round((method.depth_fraction ?? 0) * 100)}% of ViT
                depth · {method.patch_grid?.[0]}×{method.patch_grid?.[1]} patch grid, upscaled
                {stats?.retrieval_model ? ` · ${stats.retrieval_model}` : ''}
              </p>
            )}
          </div>
        )}
      </div>
    </div>
  )
}
