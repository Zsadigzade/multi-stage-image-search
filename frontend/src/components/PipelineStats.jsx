import { useState } from 'react'
import { ChevronDown } from 'lucide-react'
import clsx from 'clsx'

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

function Picker({ label, suffix, value, options, onChange, ariaLabel }) {
  return (
    <label className="flex items-center gap-1.5 text-micro text-graphite-500">
      <span>{label}</span>
      <select
        value={value}
        onChange={onChange}
        className="field px-1.5 py-1 text-micro"
        aria-label={ariaLabel}
      >
        {options}
      </select>
      {suffix && <span className="hidden lg:inline">{suffix}</span>}
    </label>
  )
}

/**
 * The measured facts about one request.
 *
 * Everything here was already on the page; what changed is that only the summary is
 * on it unconditionally. The three stage timings, the note on what stage 2 did and
 * the note on what the score means used to stack up between the search box and the
 * first photograph -- about 450 px of reading before a result. They are one click
 * away now and none of the wording is shorter.
 *
 * The panel stays mounted when collapsed, hidden rather than unrendered, so a reader
 * using find-in-page still reaches it and the claims stay in the document.
 */
export default function PipelineStats({
  results,
  retrievalModel = 'ViT-B/32',
  topK,
  counts,
  onTopKChange,
  pool,
  pools,
  onPoolChange,
  children,
}) {
  const [open, setOpen] = useState(false)

  const shown = results.results?.length ?? 0
  const candidates = results.total_candidates ?? 0
  const reordered = reorderedCount(results)

  return (
    <section className="card mb-5" data-testid="pipeline-stats">
      <div className="flex flex-wrap items-center gap-x-4 gap-y-2 px-3 py-2">
        <button
          type="button"
          onClick={() => setOpen((v) => !v)}
          aria-expanded={open}
          aria-controls="pipeline-detail"
          className="group flex items-center gap-2 text-left min-w-0 rounded
                     text-graphite-400 hover:text-paper transition-colors duration-150"
        >
          <ChevronDown
            size={13}
            className={clsx(
              'flex-shrink-0 transition-transform duration-200',
              open && 'rotate-180'
            )}
          />
          <span className="measure text-xs text-paper whitespace-nowrap">
            {results.total_ms} ms
          </span>
          <span className="text-micro whitespace-nowrap">
            {modelLabel(retrievalModel)} · {candidates} candidates · {shown} shown ·{' '}
            stage 2 moved {reordered}
          </span>
        </button>

        <div className="ml-auto flex flex-wrap items-center gap-x-4 gap-y-2">
          {pools && (
            <Picker
              label="pool"
              suffix="candidates"
              value={pool ?? ''}
              onChange={(e) => onPoolChange(e.target.value === '' ? null : Number(e.target.value))}
              ariaLabel="Number of candidates stage 1 retrieves"
              options={pools.map((option) => (
                <option key={option.label} value={option.value ?? ''}>
                  {option.label}
                </option>
              ))}
            />
          )}
          <Picker
            label="show"
            suffix="results"
            value={topK}
            onChange={(e) => onTopKChange(Number(e.target.value))}
            ariaLabel="Number of results to show"
            options={counts.map((n) => (
              <option key={n} value={n}>{n}</option>
            ))}
          />
        </div>
      </div>

      <div
        id="pipeline-detail"
        hidden={!open}
        className="border-t border-ink-800 animate-rise"
      >
        <div className="grid sm:grid-cols-3 gap-px bg-ink-800">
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
            <Stage name="Total" detail="end to end, this request" ms={results.total_ms} />
          </div>
        </div>

        <div className="px-3 py-3 space-y-2">
          <p className="max-w-[72ch] text-micro text-graphite-500" data-testid="stage2-summary">
            {reordered === 0 ? (
              <>
                Stage 2 reordered <span className="text-graphite-300">0 of {shown}</span>{' '}
                results. It re-scores stage 1&apos;s candidates with exact cosine in the
                same embedding space, so it can only separate near-ties &mdash; it is a
                correctness pass, not a second model.
              </>
            ) : (
              <>
                Stage 2 reordered{' '}
                <span className="text-graphite-300">{reordered} of {shown}</span> results,
                by exact cosine over the candidates stage 1 retrieved.
              </>
            )}
          </p>
          {children}
        </div>
      </div>
    </section>
  )
}
