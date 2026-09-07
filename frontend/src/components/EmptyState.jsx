import { EXAMPLE_QUERIES } from "../constants";
import { ArrowUpRight, Camera, Image, Search, Sparkles } from "lucide-react";

export default function EmptyState({ onPickExample }) {
  const featuredExamples = EXAMPLE_QUERIES.slice(0, 3);
  const edgeCaseExamples = EXAMPLE_QUERIES.slice(3);

  return (
    <div className="mx-auto max-w-4xl py-10 sm:py-16" data-testid="empty-state">
      <section className="relative overflow-hidden rounded-lg border border-ink-800 bg-ink-900/70 px-5 py-8 sm:px-10 sm:py-11">
        <div className="pointer-events-none absolute right-5 top-5 h-16 w-16 border-r border-t border-signal/20" />
        <div className="pointer-events-none absolute bottom-5 right-5 h-5 w-5 border-b border-r border-signal/20" />

        <div className="relative max-w-2xl">
          <div className="mb-5 flex items-center gap-2 text-micro text-signal">
            <span className="grid h-6 w-6 place-items-center rounded border border-signal/30 bg-signal/10">
              <Sparkles size={13} />
            </span>
            <span>VISUAL SEARCH / READY</span>
          </div>

          <h1 className="max-w-xl text-3xl font-semibold leading-tight tracking-tight text-paper sm:text-4xl">
            Find the right frame by describing what you see.
          </h1>
          <p className="mt-4 max-w-xl text-sm leading-6 text-graphite-300 sm:text-base">
            Search 5,000 photos with a phrase, an upload, or a camera capture.
            Your query stays private and is never added to the index.
          </p>

          <div className="mt-7 flex flex-wrap gap-2 text-xs text-graphite-400">
            <span className="flex items-center gap-1.5 rounded border border-ink-700 bg-ink-950/60 px-2.5 py-1.5">
              <Search size={13} className="text-graphite-300" /> Describe an
              image
            </span>
            <span className="flex items-center gap-1.5 rounded border border-ink-700 bg-ink-950/60 px-2.5 py-1.5">
              <Image size={13} className="text-graphite-300" /> Upload a photo
            </span>
            <span className="flex items-center gap-1.5 rounded border border-ink-700 bg-ink-950/60 px-2.5 py-1.5">
              <Camera size={13} className="text-graphite-300" /> Use camera
            </span>
          </div>
        </div>
      </section>

      <section className="mt-8" aria-labelledby="examples-heading">
        <div className="mb-3 flex items-end justify-between gap-4">
          <div>
            <p className="text-xs text-graphite-500">
              Start with a proven query
            </p>
            <h2
              id="examples-heading"
              className="mt-1 text-lg font-medium text-paper"
            >
              Try a search
            </h2>
          </div>
          <span className="measure text-micro text-graphite-600">
            06 / examples
          </span>
        </div>

        <div className="grid gap-2 sm:grid-cols-3">
          {featuredExamples.map(({ query, note }) => (
            <button
              key={query}
              type="button"
              onClick={() => onPickExample(query)}
              title={note}
              className="group flex min-h-16 items-center justify-between gap-3 rounded-md border border-ink-800
                       bg-ink-900 px-3.5 py-3 text-left text-sm text-graphite-300 transition-[border-color,background-color,color]
                       hover:border-graphite-500 hover:bg-ink-800 hover:text-paper
                       focus-visible:outline-none focus-visible:ring-2
                       focus-visible:ring-paper"
            >
              <span>{query}</span>
              <ArrowUpRight
                size={15}
                className="flex-shrink-0 text-graphite-600 transition-transform group-hover:-translate-y-0.5 group-hover:translate-x-0.5 group-hover:text-paper"
              />
            </button>
          ))}
        </div>

        <div className="mt-2 grid gap-2 sm:grid-cols-2">
          {edgeCaseExamples.map(({ query, note }) => (
            <button
              key={query}
              type="button"
              onClick={() => onPickExample(query)}
              title={note}
              className="group flex min-h-12 items-center justify-between gap-3 rounded-md border border-dashed border-ink-800
                         px-3.5 py-2.5 text-left text-xs text-graphite-400 transition-[border-color,background-color,color]
                         hover:border-graphite-600 hover:bg-ink-900 hover:text-paper
                         focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-paper"
            >
              <span>{query}</span>
              <ArrowUpRight
                size={14}
                className="flex-shrink-0 text-graphite-600 transition-transform group-hover:-translate-y-0.5 group-hover:translate-x-0.5 group-hover:text-paper"
              />
            </button>
          ))}
        </div>
      </section>

      <aside
        className="mt-8 border-l-2 border-signal/50 pl-4 text-xs leading-relaxed text-graphite-500"
        data-testid="corpus-scope"
      >
        <strong className="font-medium text-graphite-300">
          Know the collection.
        </strong>{" "}
        These are 5,000 photos across 80 everyday categories — people, animals,
        food, vehicles, and furniture. Out-of-domain searches still return the
        nearest photos, not a guaranteed match. The last example demonstrates
        that.
      </aside>
    </div>
  );
}
