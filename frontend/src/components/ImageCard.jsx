import { useState } from "react";
import { Eye, Maximize2, Search } from "lucide-react";
import clsx from "clsx";
import { scoreStrength } from "../lib/retrieval";

const STRONG_MATCH = 0.75;

function ScoreBar({ value, stage1, strength }) {
  const same = Math.abs(value - stage1) < 5e-4;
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
          className="relative block h-1 w-8 sm:w-12 rounded-full bg-ink-600 overflow-hidden"
          role="img"
          aria-label={`${Math.round(strength * 100)} per cent of the measured range for this query type`}
        >
          <span
            className="absolute inset-y-0 left-0 rounded-full bg-paper"
            style={{ width: `${Math.max(8, Math.round(strength * 100))}%` }}
          />
        </span>
      )}
      <span
        className={clsx(
          "measure text-micro",
          same ? "text-graphite-400" : "text-paper",
        )}
      >
        {value.toFixed(3)}
      </span>
    </span>
  );
}

/**
 * An action that is always there.
 *
 * These two used to live in an overlay that appeared on hover, so on the page as it
 * shipped there was nothing to say the heatmap existed until the pointer happened to
 * cross a photograph -- and nothing at all on a touch screen. They sit in the caption
 * now, dimmed until the card is hovered or focused but always rendered, always
 * clickable and always reachable by tab.
 */
function CardAction({ label, Icon, onClick, text }) {
  return (
    <button
      type="button"
      onClick={(e) => {
        e.stopPropagation();
        onClick();
      }}
      aria-label={label}
      title={label}
      className={clsx(
        "flex h-7 items-center justify-center gap-1 rounded text-graphite-500",
        text ? "w-7 sm:w-auto sm:px-2 text-micro" : "w-7",
        "opacity-70 transition-[color,opacity,background-color] duration-150 hover:bg-ink-800 hover:text-paper hover:opacity-100 focus-visible:opacity-100 group-hover:opacity-100",
      )}
    >
      <Icon size={13} />
      {text && <span className="hidden sm:inline">{text}</span>}
    </button>
  );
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
  const [imgError, setImgError] = useState(false);
  const [loaded, setLoaded] = useState(false);

  const strength = scoreStrength(
    result.rerank_score,
    scoreScale?.anchors,
    scoreScale?.mode,
  );
  const isTopResult = strength !== null && strength >= STRONG_MATCH;

  return (
    <figure className="group relative">
      <div
        className={clsx(
          "relative aspect-square overflow-hidden rounded-md bg-ink-900 border",
          "transition-[border-color,transform] duration-150 group-hover:-translate-y-0.5",
          isTopResult
            ? "border-graphite-400"
            : "border-ink-800 group-hover:border-graphite-500",
        )}
      >
        {!loaded && !imgError && (
          <div className="absolute inset-0 bg-ink-800 animate-pulse-slow" />
        )}

        {imgError ? (
          <div className="absolute inset-0 flex items-center justify-center px-2 text-center">
            <span className="measure text-micro text-graphite-600">
              {result.filename}
            </span>
          </div>
        ) : (
          <img
            src={result.thumbnail_url}
            alt={result.filename}
            loading="lazy"
            className={clsx(
              "w-full h-full object-cover transition-opacity duration-300",
              loaded ? "opacity-100" : "opacity-0",
            )}
            onLoad={() => setLoaded(true)}
            onError={() => setImgError(true)}
          />
        )}

        <span
          aria-hidden="true"
          className="absolute left-0 top-0 z-20 rounded-br-md rounded-tl-md bg-ink-950/70
                     px-1.5 py-0.5 measure text-micro text-graphite-300 backdrop-blur-sm"
        >
          {rank !== undefined ? String(rank).padStart(2, "0") : ""}
        </span>

        <button
          type="button"
          onClick={() => onOpenPreview(result)}
          className="absolute inset-0 z-10 cursor-zoom-in rounded-md"
          aria-label={`Preview ${result.filename}`}
        />

        {isTopResult && (
          <span
            data-testid="strong-match"
            title="In the top quarter of the measured range for this query type"
            className="absolute inset-x-0 bottom-0 z-20 h-0.5 bg-paper"
          />
        )}
      </div>

      <figcaption className="flex items-center gap-2 pt-2">
        <span className="sr-only">Rank {rank}</span>
        <ScoreBar
          value={result.rerank_score}
          stage1={result.retrieval_score}
          strength={strength}
        />

        <span className="ml-auto flex items-center gap-0.5">
          <CardAction
            label={`Inspect ${result.filename}`}
            Icon={Maximize2}
            text="Inspect"
            onClick={() => onOpenPreview(result)}
          />
          {query && (
            <CardAction
              label="Heatmap: show which regions matched"
              Icon={Eye}
              onClick={() => onOpenHeatmap(result)}
            />
          )}
          <CardAction
            label="Similar: search with this photo as the query"
            Icon={Search}
            onClick={() => onSimilarSearch(result)}
          />
        </span>
      </figcaption>
    </figure>
  );
}
