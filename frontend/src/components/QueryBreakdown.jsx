import { useQueries } from '@tanstack/react-query'
import { X } from 'lucide-react'

import { retrieveText } from '../services/api'
import { overlappingIds } from '../lib/retrieval'

const PER_TERM = 10

function TermRow({ term, query, overlap }) {
  const rows = query.data?.results ?? []

  return (
    <div className="min-w-0">
      <div className="flex items-baseline gap-2 mb-1.5">
        <span className="text-xs text-graphite-300 font-mono truncate">{term}</span>
        {query.isPending && <span className="text-[11px] text-graphite-500">searching…</span>}
        {query.isError && <span className="text-[11px] text-red-400">failed</span>}
      </div>

      <div className="flex gap-1 overflow-x-auto pb-1">
        {rows.map((row) => (
          <img
            key={row.image_id}
            src={row.thumbnail_url}
            alt={row.filename}
            loading="lazy"
            title={`${row.filename} · ${row.rerank_score.toFixed(3)}`}
            className={
              overlap.has(row.image_id)
                ? 'h-14 w-14 flex-shrink-0 rounded object-cover ring-2 ring-paper'
                : 'h-14 w-14 flex-shrink-0 rounded object-cover opacity-60'
            }
          />
        ))}
        {!query.isPending && rows.length === 0 && (
          <span className="text-[11px] text-graphite-500">no results</span>
        )}
      </div>
    </div>
  )
}

export default function QueryBreakdown({ terms, onClose }) {
  const queries = useQueries({
    queries: terms.map((term) => ({
      queryKey: ['breakdown', term, PER_TERM],
      queryFn: () => retrieveText(term, PER_TERM),
      staleTime: 1000 * 60 * 5,
      // The panel fires one search per term at once, on top of the main search, into
      // a 60/min bucket. main.jsx sets a global retry of 1, which would double every
      // one of them straight back into the limiter that just refused them.
      retry: false,
    })),
  })

  const overlap = overlappingIds(queries.map((q) => q.data?.results))

  // An errored query is not pending, so `every(q => !q.isPending)` counted a panel
  // where every term failed as settled -- and overlap is then 0 because nothing came
  // back, so the footer asserted the compositional gap from zero retrieved rows,
  // directly under rows reading "failed". A term that legitimately returns nothing
  // does the same thing without any error at all, so both are checked here.
  const failed = queries.some((q) => q.isError)
  const returned = queries.filter((q) => (q.data?.results?.length ?? 0) > 0).length
  const comparable = queries.every((q) => q.isSuccess) && returned === queries.length

  return (
    <section
      data-testid="query-breakdown"
      className="mb-4 border border-ink-800 rounded-lg bg-ink-900/60 p-3"
    >
      <div className="flex items-start justify-between gap-3 mb-3">
        <div>
          <h2 className="text-xs text-graphite-300">Each term on its own</h2>
          <p className="text-[11px] text-graphite-500 mt-0.5 max-w-prose">
            CLIP turns the whole query into a single vector, so a compound query lands
            between its concepts rather than at their intersection. Images returned for
            more than one term are outlined.
          </p>
        </div>
        <button
          type="button"
          onClick={onClose}
          aria-label="Close the breakdown"
          className="text-graphite-500 hover:text-graphite-300 flex-shrink-0"
        >
          <X size={14} />
        </button>
      </div>

      <div className="space-y-3">
        {terms.map((term, i) => (
          <TermRow key={term} term={term} query={queries[i]} overlap={overlap} />
        ))}
      </div>

      {!comparable && (failed || returned < queries.length) && (
        <p className="mt-3 text-[11px] text-graphite-500" data-testid="breakdown-incomparable">
          {failed
            ? 'Some terms could not be searched, so the terms cannot be compared.'
            : 'Some terms returned nothing, so the terms cannot be compared.'}
        </p>
      )}

      {comparable && (
        <p className="mt-3 text-[11px] text-graphite-500" data-testid="breakdown-overlap">
          {overlap.size === 0 ? (
            <>
              <span className="text-graphite-400">No image</span> is in the top {PER_TERM} for
              more than one term. This is the compositional gap: each concept is retrieved
              well on its own and the combination is not.
            </>
          ) : (
            <>
              <span className="text-graphite-400">
                {overlap.size} image{overlap.size === 1 ? '' : 's'}
              </span>{' '}
              appear in the top {PER_TERM} for more than one term.
            </>
          )}
        </p>
      )}
    </section>
  )
}
