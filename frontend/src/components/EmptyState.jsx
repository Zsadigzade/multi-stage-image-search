import { EXAMPLE_QUERIES } from '../constants'

export default function EmptyState({ onPickExample }) {
  return (
    <div className="mx-auto max-w-2xl py-16 text-center" data-testid="empty-state">
      <p className="mb-2 text-2xl font-semibold text-paper">
        Search 5,000 photos by describing them
      </p>
      <p className="text-sm text-graphite-400">
        Type a description, paste an image URL, or upload a photo. Nothing you
        search with is added to the index.
      </p>

      <div className="mt-10 mb-3 text-xs text-graphite-400">Try one</div>
      <div className="flex flex-wrap justify-center gap-2">
        {EXAMPLE_QUERIES.map(({ query, note }) => (
          <button
            key={query}
            type="button"
            onClick={() => onPickExample(query)}
            title={note}
            className="rounded-full border border-ink-700 bg-ink-900 px-3.5 py-1.5
                       text-sm text-graphite-300 transition-colors
                       hover:border-graphite-500 hover:text-paper
                       focus-visible:outline-none focus-visible:ring-2
                       focus-visible:ring-paper"
          >
            {query}
          </button>
        ))}
      </div>

      <p className="mt-8 text-xs leading-relaxed text-graphite-400">
        Single nouns are what it does best: 86% of the top 10 are correct. Two
        things at once drops to 15%, and two of the examples show that.
      </p>

      <p
        className="mt-3 text-xs leading-relaxed text-graphite-500"
        data-testid="corpus-scope"
      >
        These are 5,000 photos of 80 everyday categories — people, animals, food,
        vehicles, furniture. Ask for something outside them and you still get
        results: the nearest photos it has, not a match. The last example is there
        to show you that.
      </p>
    </div>
  )
}
