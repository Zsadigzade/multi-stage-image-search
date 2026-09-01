import { useState } from 'react'
import { Eye, Search, Star } from 'lucide-react'
import clsx from 'clsx'
import { scoreStrength } from '../lib/search'

const STRONG_MATCH = 0.75

function ScoreBar({ value, stage1, strength }) {
  const same = Math.abs(value - stage1) < 5e-4
  return (
    <span
      className="flex items-center gap-1.5 flex-shrink-0"
      title={
        same
          ? `cosine similarity ${value.toFixed(4)} — stage 2 left it unchanged`
          : `stage 1 ${stage1.toFixed(4)} → stage 2 ${value.toFixed(4)}`
      }
    >
      {strength !== null && (
        <span
          className="relative block h-1.5 w-10 rounded-full bg-gray-700 overflow-hidden"
          role="img"
          aria-label={`${Math.round(strength * 100)} per cent of the measured range for this query type`}
        >
          <span
            className="absolute inset-y-0 left-0 rounded-full bg-primary-400"
            style={{ width: `${Math.max(4, Math.round(strength * 100))}%` }}
          />
        </span>
      )}
      <span
        className={clsx(
          'score-badge font-mono tabular-nums',
          same ? 'bg-gray-800 text-gray-300' : 'bg-primary-900/60 text-primary-200'
        )}
      >
        {value.toFixed(3)}
      </span>
    </span>
  )
}

export default function ImageCard({
  result,
  rank,
  query,
  scoreScale,
  onOpenPreview,
  onOpenHeatmap,
  onSimilarSearch,
}) {
  const [imgError, setImgError] = useState(false)
  const [loaded, setLoaded] = useState(false)

  const strength = scoreStrength(result.rerank_score, scoreScale?.anchors, scoreScale?.mode)
  const isTopResult = strength !== null && strength >= STRONG_MATCH

  return (
    <div
      className={clsx(
        'card group relative cursor-pointer transition-all duration-200',
        'hover:border-primary-500/60 hover:shadow-lg hover:shadow-primary-900/20',
        'hover:-translate-y-0.5',
        isTopResult && 'ring-1 ring-primary-500/30'
      )}
    >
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

        <button
          type="button"
          onClick={() => onOpenPreview(result)}
          className="absolute inset-0 z-10 cursor-zoom-in focus:outline-none
                     focus-visible:ring-2 focus-visible:ring-inset focus-visible:ring-primary-400"
          aria-label={`Preview ${result.filename}`}
        />

        {rank !== undefined && (
          <span
            className="absolute top-2 left-2 z-20 rounded-md bg-black/70 px-1.5 py-0.5
                       font-mono text-[11px] tabular-nums text-gray-200 backdrop-blur-sm"
            aria-label={`Result ${rank}`}
          >
            {rank}
          </span>
        )}

        {isTopResult && (
          <span
            data-testid="strong-match"
            title="In the top quarter of the measured range for this query type"
            className="absolute top-2 right-2 z-20 rounded-full bg-black/70 p-1 backdrop-blur-sm"
          >
            <Star size={10} className="text-primary-300 fill-primary-300" />
          </span>
        )}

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

      <div className="px-2.5 py-2 flex items-center justify-between gap-1">
        <span className="text-xs text-gray-400 truncate flex-1 mr-1" title={result.filename}>
          {result.filename}
        </span>
        <ScoreBar
          value={result.rerank_score}
          stage1={result.retrieval_score}
          strength={strength}
        />
      </div>
    </div>
  )
}
