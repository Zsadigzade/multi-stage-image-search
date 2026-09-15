import { useSyncExternalStore } from 'react'

// Below this the download is a config or tokenizer file, not the weights, and a line
// reading "100% of 0 MB" says nothing true about the wait ahead.
const WORTH_QUOTING = 1e6

function megabytes(bytes) {
  return `${Math.round(bytes / 1e6)} MB`
}

export default function ModelStatus({ subscribe, getSnapshot }) {
  const downloads = useSyncExternalStore(subscribe, getSnapshot, getSnapshot)
  if (downloads.length === 0) return null

  return (
    <div
      role="status"
      data-testid="model-status"
      className="fixed inset-x-0 bottom-0 z-[60] border-t border-ink-700 bg-ink-900/95 px-4 py-2.5 backdrop-blur"
    >
      <div className="max-w-6xl mx-auto space-y-1.5">
        {downloads.map(({ model, label, loaded, total }) => {
          const percent =
            total >= WORTH_QUOTING ? Math.min(100, Math.round((loaded / total) * 100)) : null
          return (
            <div key={model} className="flex items-center gap-3">
              <span className="relative block h-1 w-16 flex-shrink-0 overflow-hidden rounded-full bg-ink-600">
                <span
                  className="absolute inset-y-0 left-0 rounded-full bg-signal"
                  style={{ width: `${percent ?? 8}%` }}
                />
              </span>
              <p className="text-micro text-graphite-400">
                Downloading the {label}
                {percent !== null && ` — ${percent}% of ${megabytes(total)}`}. This happens
                once; the browser keeps it, so later searches start immediately.
              </p>
            </div>
          )
        })}
      </div>
    </div>
  )
}
