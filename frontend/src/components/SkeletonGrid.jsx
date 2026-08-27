// Grey placeholder cards shown while a search is running. Same grid and same
// shape as the real results, so the page does not jump when they arrive.
export default function SkeletonGrid({ count = 24 }) {
  return (
    <div
      className="grid grid-cols-2 sm:grid-cols-3 md:grid-cols-4 lg:grid-cols-5 gap-3"
      data-testid="skeleton-grid"
      aria-busy="true"
      aria-label="Loading results"
    >
      {Array.from({ length: count }, (_, i) => (
        <div key={i} className="card overflow-hidden">
          <div className="aspect-square bg-gray-800 animate-pulse-slow" />
          <div className="px-2.5 py-2 flex items-center justify-between gap-2">
            <div className="h-2.5 bg-gray-800 rounded flex-1 animate-pulse-slow" />
            <div className="h-2.5 w-8 bg-gray-800 rounded animate-pulse-slow" />
          </div>
        </div>
      ))}
    </div>
  )
}
