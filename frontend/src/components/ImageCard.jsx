import { useState } from 'react'
import { Eye, Search } from 'lucide-react'
import clsx from 'clsx'
import { scoreStrength } from '../lib/search'

const STRONG_MATCH = 0.75

function ScoreBar({ value, stage1, strength }) {
  const same = Math.abs(value - stage1) < 5e-4
  return (
    <span
      className="flex items-center gap-2 flex-shrink-0"
      title={
        same
          ? `cosine similarity ${value.toFixed(4)} — stage 2 left it unchanged`
          : `stage 1 ${stage1.toFixed(4)} → stage 2 ${value.toFixed(4)}`
      }
    >
      {strength !== null && (
        <span
          className="relative block h-0.5 w-8 bg-ink-600"
          role="img"
          aria-label={`${Math.round(strength * 100)} per cent of the measured range for this query type`}
        >
          <span
            className="absolute inset-y-0 left-0 bg-paper"
            style={{ width: `${Math.max(4, Math.round(strength * 100))}%` }}
          />
        </span>
      )}
      <span className={clsx('measure text-micro', same ? 'text-graphite-400' : 'text-paper')}>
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
    <figure className="group relative">
      <div
        className={clsx(
          'relative aspect-square overflow-hidden bg-ink-900 border transition-colors duration-150',
          isTopResult ? 'border-graphite-400' : 'border-ink-800 group-hover:border-graphite-500'
        )}
      >
        {!loaded && !imgError && <div className="absolute inset-0 bg-ink-800 animate-pulse-slow" />}

        {imgError ? (
          <div className="absolute inset-0 flex items-center justify-center px-2 text-center">
            <span className="measure text-micro text-ink-600">{result.filename}</span>
          </div>
        ) : (
          <img
            src={result.thumbnail_url}
            alt={result.filename}
            loading="lazy"
            className={clsx(
              'w-full h-full object-cover transition-opacity duration-300',
              loaded ? 'opacity-100' : 'opacity-0'
            )}
            onLoad={() => setLoaded(true)}
            onError={() => setImgError(true)}
          />
        )}

        <button
          type="button"
          onClick={() => onOpenPreview(result)}
          className="absolute inset-0 z-10 cursor-zoom-in"
          aria-label={`Preview ${result.filename}`}
        />

        {isTopResult && (
          <span
            data-testid="strong-match"
            title="In the top quarter of the measured range for this query type"
            className="absolute inset-x-0 bottom-0 z-20 h-0.5 bg-paper"
          />
        )}

        <div
          className="absolute inset-0 z-20 flex items-end justify-center gap-2 pb-3 bg-ink-950/0
                     opacity-0 pointer-events-none transition-opacity duration-150
                     group-hover:opacity-100 group-hover:bg-ink-950/70
                     focus-within:opacity-100 focus-within:bg-ink-950/70
                     [&>button]:pointer-events-auto"
        >
          {query && (
            <button
              onClick={(e) => { e.stopPropagation(); onOpenHeatmap(result) }}
              className="btn flex items-center gap-1.5 bg-ink-950/80 text-micro"
              title="Show which regions matched"
            >
              <Eye size={12} />
              Heatmap
            </button>
          )}
          <button
            onClick={(e) => { e.stopPropagation(); onSimilarSearch(result) }}
            className="btn flex items-center gap-1.5 bg-ink-950/80 text-micro"
            title="Search with this photo as the query"
          >
            <Search size={12} />
            Similar
          </button>
        </div>
      </div>

      <figcaption className="flex items-baseline justify-between gap-2 pt-1.5">
        <span className="measure text-micro text-graphite-500" aria-label={`Rank ${rank}`}>
          {rank !== undefined ? String(rank).padStart(2, '0') : ''}
        </span>
        <ScoreBar
          value={result.rerank_score}
          stage1={result.retrieval_score}
          strength={strength}
        />
      </figcaption>
    </figure>
  )
}
