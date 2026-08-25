import { Layers, Filter, Clock } from 'lucide-react'

/**
 * What the three stages cost, and how many candidates each one saw.
 *
 * The API has always returned retrieval_ms, rerank_ms and total_candidates, and
 * the UI rendered them as four unlabelled monospace numbers in a row. The
 * staged pipeline is the whole point of this project, so it is worth showing
 * what each stage did rather than only how long the whole thing took.
 *
 * Stage 2 is described as re-scoring, not as improving anything. Measured over
 * 5 000 queries it changed the top 10 for one of them and moved no metric.
 */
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

export default function PipelineStats({ results, topK, counts, onTopKChange }) {
  const shown = results.results?.length ?? 0
  const candidates = results.total_candidates ?? 0

  return (
    <div className="mb-4" data-testid="pipeline-stats">
      <div className="grid sm:grid-cols-3 gap-px bg-gray-800 border border-gray-800 rounded-lg overflow-hidden">
        <div className="bg-gray-900">
          <Stage
            Icon={Layers}
            name="Stage 1 — retrieval"
            detail={`CLIP ViT-B/32 → ${candidates} candidates`}
            ms={results.retrieval_ms}
          />
        </div>
        <div className="bg-gray-900">
          <Stage
            Icon={Filter}
            name="Stage 2 — re-scoring"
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

      {/* Result count. Lives with the counts rather than in the header: it is a
          property of the results, and it only means anything once there are
          some. It is part of the query key, so changing it refetches. */}
      <label className="flex items-center justify-end gap-1.5 mt-2 text-xs text-gray-500">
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
  )
}
