import { Layers, Filter, Clock } from 'lucide-react'

// Shows what each stage cost and how many candidates it looked at. The staged
// pipeline is the point of the project, so it is worth showing per stage instead
// of one total.
//
// Stage 2 is labelled re-scoring, not reranking. Over 5000 test queries it changed
// the top 10 for exactly one of them.
function Stage({ Icon, name, detail, ms }) {
  return (
    <div className="flex items-center gap-2 px-3 py-2">
      <Icon size={14} className="text-primary-400 flex-shrink-0" />
      <div className="min-w-0">
        <div className="text-xs text-gray-300 whitespace-nowrap">{name}</div>
        <div className="text-[11px] text-gray-500 whitespace-nowrap">{detail}</div>
      </div>
      <div className="ml-auto font-mono text-xs text-gray-400 whitespace-nowrap">
        {ms} ms
      </div>
    </div>
  )
}

// How many of the shown results stage 2 actually moved.
//
// Stage 2 re-scores stage 1's candidates with exact cosine in the same embedding
// space, so it can only separate near-ties the index got slightly wrong. Over
// 5000 caption queries it changed the top 10 for one, and over 318 phrase queries
// for none. That is the project's central honesty claim, and until now it lived
// in a sentence in a report and inside a modal nobody has to open. Counting it
// per search puts it on the screen a reader looks at first.
export function reorderedCount(results) {
  const rows = results.results ?? []
  const byStage1 = [...rows].sort((a, b) => b.retrieval_score - a.retrieval_score)
  return rows.reduce((n, row, i) => (byStage1[i].image_id === row.image_id ? n : n + 1), 0)
}

export default function PipelineStats({
  results,
  topK,
  counts,
  onTopKChange,
  pool,
  pools,
  onPoolChange,
}) {
  const shown = results.results?.length ?? 0
  const candidates = results.total_candidates ?? 0
  const reordered = reorderedCount(results)

  return (
    <div className="mb-4" data-testid="pipeline-stats">
      <div className="grid sm:grid-cols-3 gap-px bg-gray-800 border border-gray-800 rounded-lg overflow-hidden">
        <div className="bg-gray-900">
          <Stage
            Icon={Layers}
            name="Stage 1: retrieval"
            detail={`CLIP ViT-B/32 → ${candidates} candidates`}
            ms={results.retrieval_ms}
          />
        </div>
        <div className="bg-gray-900">
          <Stage
            Icon={Filter}
            name="Stage 2: re-scoring"
            detail={`exact cosine → ${shown} shown`}
            ms={results.rerank_ms}
          />
        </div>
        <div className="bg-gray-900">
          <Stage
            Icon={Clock}
            name="Total"
            detail="end to end, this request"
            ms={results.total_ms}
          />
        </div>
      </div>

      {/* What stage 2 did to this page, stated rather than implied. */}
      <p
        className="mt-2 text-[11px] text-gray-500"
        data-testid="stage2-summary"
      >
        {reordered === 0 ? (
          <>
            Stage 2 reordered <span className="text-gray-400">0 of {shown}</span> results.
            It re-scores stage 1&apos;s candidates with exact cosine in the same embedding
            space, so it can only separate near-ties &mdash; it is a correctness pass,
            not a second model.
          </>
        ) : (
          <>
            Stage 2 reordered <span className="text-gray-400">{reordered} of {shown}</span>{' '}
            results, by exact cosine over the candidates stage 1 retrieved.
          </>
        )}
      </p>

      <div className="flex flex-wrap items-center justify-end gap-x-4 gap-y-1 mt-2 text-xs text-gray-500">
        {/* The candidate pool. Stage 1 fetches this many and stage 2 can only
            reorder them, so it is the ceiling on everything downstream. Measured
            with exact search: recall@50 89.4%, @100 96.0%, @200 98.7% -- widening
            50 to 100 buys 6.6 points of reachable ceiling for a few milliseconds.
            The default is left at 50 because that is what every number in
            reports/ was measured at. */}
        {pools && (
          <label className="flex items-center gap-1.5">
            <span>pool</span>
            <select
              value={pool ?? ''}
              onChange={(e) => onPoolChange(e.target.value === '' ? null : Number(e.target.value))}
              className="bg-gray-800 border border-gray-700 rounded px-1.5 py-0.5
                         text-gray-300 font-mono focus:outline-none
                         focus:border-gray-500 cursor-pointer"
              aria-label="Number of candidates stage 1 retrieves"
            >
              {pools.map((option) => (
                <option key={option.label} value={option.value ?? ''}>
                  {option.label}
                </option>
              ))}
            </select>
            <span>candidates</span>
          </label>
        )}

        {/* Result count. Lives with the counts rather than in the header: it is a
            property of the results, and it only means anything once there are
            some. It is part of the query key, so changing it refetches. */}
        <label className="flex items-center gap-1.5">
          <span>show</span>
          <select
            value={topK}
            onChange={(e) => onTopKChange(Number(e.target.value))}
            className="bg-gray-800 border border-gray-700 rounded px-1.5 py-0.5
                       text-gray-300 font-mono focus:outline-none
                       focus:border-gray-500 cursor-pointer"
            aria-label="Number of results to show"
          >
            {counts.map((n) => (
              <option key={n} value={n}>{n}</option>
            ))}
          </select>
          <span>results</span>
        </label>
      </div>
    </div>
  )
}
