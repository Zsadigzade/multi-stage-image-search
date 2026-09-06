import { AlertTriangle } from 'lucide-react'

export default function ErrorCard({ failure }) {
  return (
    <div
      className="card p-5 flex items-start gap-3 border-red-900/50"
      data-testid={`error-${failure.kind}`}
    >
      <AlertTriangle size={18} className="text-red-400 flex-shrink-0 mt-0.5" />
      <div>
        <p className="text-sm font-medium text-red-300">{failure.title}</p>
        <p className="text-xs text-graphite-400 mt-1">{failure.detail}</p>
      </div>
    </div>
  )
}
