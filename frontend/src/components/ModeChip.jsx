import { MODE_LABELS } from '../constants'

export default function ModeChip({ mode, described, autoSwitchedFrom, onSearchAsText }) {
  const { label, Icon } = MODE_LABELS[mode]

  return (
    <div className="flex flex-wrap items-center gap-2 mb-3 text-xs" data-testid="mode-chip">
      <span className="inline-flex items-center gap-1.5 rounded-full border border-ink-700
                       bg-ink-900 px-2.5 py-1 text-graphite-300">
        <Icon size={12} className="text-signal" />
        Searching by {label}
      </span>
      <span className="truncate max-w-md text-graphite-400" title={described}>
        {described}
      </span>

      {autoSwitchedFrom && (
        <button
          onClick={onSearchAsText}
          className="rounded px-1.5 py-1 text-paper underline underline-offset-2
                     hover:bg-ink-900 transition-colors duration-150"
        >
          search this as text instead
        </button>
      )}
    </div>
  )
}
