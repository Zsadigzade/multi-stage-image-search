import { EXAMPLE_QUERIES } from '../constants'

export default function EmptyState({ onPickExample }) {
  return (
    <div className="mx-auto max-w-2xl py-16 text-center" data-testid="empty-state">
      <p className="mb-2 text-2xl font-semibold text-gray-200">
        Search 5,000 photos by describing them
      </p>
      <p className="text-sm text-gray-400">
        Type a description, paste an image URL, or upload a photo. Nothing you
        search with is added to the index.
      </p>

      <p className="mt-10 mb-3 text-xs uppercase tracking-wide text-gray-400">
        Try one
      </p>
      <div className="flex flex-wrap justify-center gap-2">
        {EXAMPLE_QUERIES.map(({ query, note }) => (
          <button
            key={query}
            type="button"
            onClick={() => onPickExample(query)}
            title={note}
            className="rounded-full border border-gray-700 bg-gray-900 px-3.5 py-1.5
                       text-sm text-gray-300 transition-colors
                       hover:border-primary-500 hover:text-white
                       focus-visible:outline-none focus-visible:ring-2
                       focus-visible:ring-primary-400"
          >
            {query}
          </button>
        ))}
      </div>

      <p className="mt-8 text-xs leading-relaxed text-gray-400">
        Single nouns are what it does best: 86% of the top 10 are correct. Two
        things at once drops to 15%, and the last two examples show that.
      </p>
    </div>
  )
}
