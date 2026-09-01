import { useQueries } from '@tanstack/react-query'
import { X } from 'lucide-react'

import { searchText } from '../services/api'
import { overlappingIds } from '../lib/search'

// How many results each term shows. Ten, because the measured weakness is
// reported at P@10 and this panel should be readable against that number.
const PER_TERM = 10

// Why this exists.
//
// The system is good at single concepts and bad at combining them. Measured over
// 318 phrase queries: P@10 is 86.3% on single nouns like `dog`, 63.3% on head
// categories like `person`, and 15.1% on pairs like `dog and couch`. CLIP encodes
// a query as one vector, so `dog and couch` lands somewhere between the two
// concepts rather than at their intersection, and the nearest images are often
// strongly one or the other.
//
// Running each term on its own and marking the images that come back for more
// than one shows exactly that. A thin overlap row is the failure, made visible.
//
// It runs only when asked. Each term is a full search, so doing this
// automatically would triple the cost and the rate-limit budget of every compound
// query, and most queries do not need it.
function TermRow({ term, query, overlap }) {
  const rows = query.data?.results ?? []

  return (
    <div className="min-w-0">
      <div className="flex items-baseline gap-2 mb-1.5">
        <span className="text-xs text-gray-300 font-mono truncate">{term}</span>
        {query.isPending && <span className="text-[11px] text-gray-600">searching…</span>}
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
                ? 'h-14 w-14 flex-shrink-0 rounded object-cover ring-2 ring-primary-400'
                : 'h-14 w-14 flex-shrink-0 rounded object-cover opacity-60'
            }
          />
        ))}
        {!query.isPending && rows.length === 0 && (
          <span className="text-[11px] text-gray-600">no results</span>
        )}
      </div>
    </div>
  )
}

export default function QueryBreakdown({ terms, onClose }) {
  const queries = useQueries({
    queries: terms.map((term) => ({
      queryKey: ['breakdown', term, PER_TERM],
      queryFn: () => searchText(term, PER_TERM),
      staleTime: 1000 * 60 * 5,
    })),
  })

  const overlap = overlappingIds(queries.map((q) => q.data?.results))
  const settled = queries.every((q) => !q.isPending)

  return (
    <section
      data-testid="query-breakdown"
      className="mb-4 border border-gray-800 rounded-lg bg-gray-900/60 p-3"
    >
      <div className="flex items-start justify-between gap-3 mb-3">
        <div>
          <h2 className="text-xs text-gray-300">Each term on its own</h2>
          <p className="text-[11px] text-gray-500 mt-0.5 max-w-prose">
            CLIP turns the whole query into a single vector, so a compound query lands
            between its concepts rather than at their intersection. Images returned for
            more than one term are outlined.
          </p>
        </div>
        <button
          type="button"
          onClick={onClose}
          aria-label="Close the breakdown"
          className="text-gray-500 hover:text-gray-300 flex-shrink-0"
        >
          <X size={14} />
        </button>
      </div>

      <div className="space-y-3">
        {terms.map((term, i) => (
          <TermRow key={term} term={term} query={queries[i]} overlap={overlap} />
        ))}
      </div>

      {settled && (
        <p className="mt-3 text-[11px] text-gray-500" data-testid="breakdown-overlap">
          {overlap.size === 0 ? (
            <>
              <span className="text-gray-400">No image</span> is in the top {PER_TERM} for
              more than one term. This is the compositional gap: each concept is retrieved
              well on its own and the combination is not.
            </>
          ) : (
            <>
              <span className="text-gray-400">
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
