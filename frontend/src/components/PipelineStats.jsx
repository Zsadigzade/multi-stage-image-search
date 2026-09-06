function Stage({ name, detail, ms }) {
  return (
    <div className="flex items-baseline gap-3 px-3 py-2.5">
      <div className="min-w-0">
        <div className="text-xs text-graphite-300 whitespace-nowrap">{name}</div>
        <div className="text-micro text-graphite-500 whitespace-nowrap">{detail}</div>
      </div>
      <div className="ml-auto measure text-xs text-paper whitespace-nowrap">{ms} ms</div>
    </div>
  )
}

export function reorderedCount(results) {
  const rows = results.results ?? []
  const byStage1 = [...rows].sort((a, b) => b.retrieval_score - a.retrieval_score)
  return rows.reduce((n, row, i) => (byStage1[i].image_id === row.image_id ? n : n + 1), 0)
}

const MODEL_LABELS = {
  'ViT-B/32': 'CLIP ViT-B/32',
  'ViT-L/14': 'CLIP ViT-L/14',
  'facebook/dinov2-base': 'DINOv2 ViT-B/14',
}

function modelLabel(name) {
  return MODEL_LABELS[name] ?? name ?? 'stage 1'
}

export default function PipelineStats({
  results,
  retrievalModel = 'ViT-B/32',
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
      <div className="grid sm:grid-cols-3 gap-px bg-ink-800 border border-ink-800 rounded overflow-hidden">
        <div className="bg-ink-900">
          <Stage
            name="Stage 1, retrieval"
            detail={`${modelLabel(retrievalModel)} → ${candidates} candidates`}
            ms={results.retrieval_ms}
          />
        </div>
        <div className="bg-ink-900">
          <Stage
            name="Stage 2, re-scoring"
            detail={`exact cosine → ${shown} shown`}
            ms={results.rerank_ms}
          />
        </div>
        <div className="bg-ink-900">
          <Stage
            name="Total"
            detail="end to end, this request"
            ms={results.total_ms}
          />
        </div>
      </div>

      <p
        className="mt-2 max-w-[72ch] text-micro text-graphite-500"
        data-testid="stage2-summary"
      >
        {reordered === 0 ? (
          <>
            Stage 2 reordered <span className="text-graphite-400">0 of {shown}</span> results.
            It re-scores stage 1&apos;s candidates with exact cosine in the same embedding
            space, so it can only separate near-ties &mdash; it is a correctness pass,
            not a second model.
          </>
        ) : (
          <>
            Stage 2 reordered <span className="text-graphite-400">{reordered} of {shown}</span>{' '}
            results, by exact cosine over the candidates stage 1 retrieved.
          </>
        )}
      </p>

      <div className="flex flex-wrap items-center justify-end gap-x-4 gap-y-1 mt-2 text-xs text-graphite-500">
        {pools && (
          <label className="flex items-center gap-1.5">
            <span>pool</span>
            <select
              value={pool ?? ''}
              onChange={(e) => onPoolChange(e.target.value === '' ? null : Number(e.target.value))}
              className="field px-1.5 py-0.5 text-xs"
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

        <label className="flex items-center gap-1.5">
          <span>show</span>
          <select
            value={topK}
            onChange={(e) => onTopKChange(Number(e.target.value))}
            className="field px-1.5 py-0.5 text-xs"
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
