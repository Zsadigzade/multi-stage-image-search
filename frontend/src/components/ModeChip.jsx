import { MODE_LABELS } from '../constants'

export default function ModeChip({ mode, described, autoSwitchedFrom, onSearchAsText }) {
  const { label, Icon } = MODE_LABELS[mode]

  return (
    <div className="flex flex-wrap items-center gap-2 mb-3 text-xs" data-testid="mode-chip">
      <span className="inline-flex items-center gap-1.5 bg-gray-800/80 border border-gray-700
                       rounded-full px-2.5 py-1 text-gray-300">
        <Icon size={12} className="text-primary-400" />
        Searching by {label}
      </span>
      <span className="text-gray-500 truncate max-w-md" title={described}>
        {described}
      </span>

      {autoSwitchedFrom && (
        <button
          onClick={onSearchAsText}
          className="text-primary-400 hover:text-primary-300 underline underline-offset-2"
        >
          search this as text instead
        </button>
      )}
    </div>
  )
}
