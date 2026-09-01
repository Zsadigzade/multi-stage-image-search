import { useState } from 'react'
import { Eye, Search, Star } from 'lucide-react'
import clsx from 'clsx'
import { scoreStrength } from '../lib/search'

// How close a result has to be to the measured ceiling to be called a strong
// match. Not a confidence: it is a position on a scale whose ends were measured,
// and it is only used to decide whether to draw the star.
const STRONG_MATCH = 0.75

// A raw CLIP cosine, shown honestly.
//
// This used to print `value * 100` with a percent sign. Cross-modal cosine does
// not live on 0..1 -- measured on this index a text query scores about 0.24 for
// nonsense and 0.34 for a good match -- so every card on a page showed within a
// point or two of the same number, and a meaningless query still showed 24%.
//
// The bar is scaled between measured anchors (see backend/score_scale.py) so that
// empty means "indistinguishable from a query about nothing" and full means "as
// good as this index gets". The cosine itself is printed beside it, because the
// bar is a reading aid and the number is the measurement. With no anchors
// shipped, the number is shown alone rather than against a scale nobody measured.
function ScoreBar({ value, stage1, strength }) {
  // One score, not two. Stage 2 re-scores in the same embedding space as stage 1,
  // so on this index the two numbers are identical on almost every card -- printing
  // both spent half the footer restating one value and squeezed the filename down
  // to an ellipsis. The stage 1 score is in the tooltip, and the preview shows both
  // side by side for the one result in five thousand where they differ.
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
        <span className="relative block h-1 w-8 rounded-full bg-gray-800 overflow-hidden">
          <span
            className="absolute inset-y-0 left-0 rounded-full bg-primary-500"
            style={{ width: `${Math.round(strength * 100)}%` }}
          />
        </span>
      )}
      <span
        className={clsx(
          'score-badge font-mono',
          same ? 'bg-gray-800 text-gray-400' : 'bg-primary-900/60 text-primary-300'
        )}
      >
        {value.toFixed(3)}
      </span>
    </span>
  )
}

export default function ImageCard({
  result,
  query,
  scoreScale,
  onOpenPreview,
  onOpenHeatmap,
  onSimilarSearch,
}) {
  const [imgError, setImgError] = useState(false)
  const [loaded, setLoaded] = useState(false)

  // Against the measured scale, not against 1.0. The old test was
  // `rerank_score >= 0.9`, which no text search has ever satisfied: the highest
  // cosine measured anywhere on this index is 0.34, so the star and the ring were
  // dead code for every text query and only ever fired on image-to-image.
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
          <div
            data-testid="strong-match"
            className="absolute top-2 left-2 z-20 bg-primary-600/90 rounded-full p-0.5"
          >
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
        <ScoreBar
          value={result.rerank_score}
          stage1={result.retrieval_score}
          strength={strength}
        />
      </div>
    </div>
  )
}
