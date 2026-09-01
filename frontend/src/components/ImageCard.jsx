import { useState } from 'react'
import { Eye, Search, Star } from 'lucide-react'
import clsx from 'clsx'

function ScoreBadge({ label, value, color }) {
  return (
    <span className={clsx('score-badge', color)}>
      {label} {(value * 100).toFixed(0)}%
    </span>
  )
}

export default function ImageCard({
  result,
  query,
  onOpenPreview,
  onOpenHeatmap,
  onSimilarSearch,
}) {
  const [imgError, setImgError] = useState(false)
  const [loaded, setLoaded] = useState(false)

  const isTopResult = result.rerank_score >= 0.9

  return (
    <div
      className={clsx(
        'card group relative cursor-pointer transition-all duration-200',
        'hover:border-primary-500/60 hover:shadow-lg hover:shadow-primary-900/20',
        'hover:-translate-y-0.5',
        isTopResult && 'ring-1 ring-primary-500/30'
      )}
    >
      {/* Image */}
      <div className="relative aspect-square bg-gray-800 overflow-hidden">
        {!loaded && !imgError && (
          <div className="absolute inset-0 bg-gray-800 animate-pulse-slow" />
        )}

        {imgError ? (
          <div className="absolute inset-0 flex items-center justify-center text-gray-700">
            <span className="text-xs text-center px-2">{result.filename}</span>
          </div>
        ) : (
          <img
            src={result.thumbnail_url}
            alt={result.filename}
            loading="lazy"
            className={clsx(
              'w-full h-full object-cover transition-all duration-300',
              'group-hover:scale-105',
              loaded ? 'opacity-100' : 'opacity-0'
            )}
            onLoad={() => setLoaded(true)}
            onError={() => setImgError(true)}
          />
        )}

        {/* Opens the preview. It is a real button covering the image rather than
            an onClick on the card, so it is reachable by keyboard and announces
            itself — and it sits below the action overlay, because a button
            nested inside another button is invalid and swallows its own clicks. */}
        <button
          type="button"
          onClick={() => onOpenPreview(result)}
          className="absolute inset-0 z-10 cursor-zoom-in focus:outline-none
                     focus-visible:ring-2 focus-visible:ring-inset focus-visible:ring-primary-400"
          aria-label={`Preview ${result.filename}`}
        />

        {/* Top-result star badge */}
        {isTopResult && (
          <div className="absolute top-2 left-2 z-20 bg-primary-600/90 rounded-full p-0.5">
            <Star size={10} className="text-white fill-white" />
          </div>
        )}

        {/* Hover action overlay */}
        <div className="absolute inset-0 z-20 bg-black/0 group-hover:bg-black/40 transition-all duration-200 flex items-end justify-center pb-3 gap-2 opacity-0 group-hover:opacity-100 pointer-events-none [&>button]:pointer-events-auto">
          {query && (
            <button
              onClick={(e) => { e.stopPropagation(); onOpenHeatmap(result) }}
              className="flex items-center gap-1 bg-white/10 backdrop-blur-sm hover:bg-white/20 text-white text-xs px-2.5 py-1.5 rounded-lg transition-colors"
              title="Show attention heatmap"
            >
              <Eye size={12} />
              Heatmap
            </button>
          )}
          <button
            onClick={(e) => { e.stopPropagation(); onSimilarSearch(result) }}
            className="flex items-center gap-1 bg-white/10 backdrop-blur-sm hover:bg-white/20 text-white text-xs px-2.5 py-1.5 rounded-lg transition-colors"
            title="Find similar images"
          >
            <Search size={12} />
            Similar
          </button>
        </div>
      </div>

      {/* Footer: scores */}
      <div className="px-2.5 py-2 flex items-center justify-between gap-1">
        <span className="text-xs text-gray-500 truncate flex-1 mr-1" title={result.filename}>
          {result.filename}
        </span>
        <div className="flex gap-1 flex-shrink-0">
          <ScoreBadge
            label="R"
            value={result.retrieval_score}
            color="bg-gray-800 text-gray-400"
          />
          <ScoreBadge
            label=""
            value={result.rerank_score}
            color="bg-primary-900/60 text-primary-300"
          />
        </div>
      </div>
    </div>
  )
}
