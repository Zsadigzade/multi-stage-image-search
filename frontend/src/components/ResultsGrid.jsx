import ImageCard from './ImageCard'

export default function ResultsGrid({ results, query, onOpenHeatmap, onSimilarSearch }) {
  return (
    <div className="grid grid-cols-2 sm:grid-cols-3 md:grid-cols-4 lg:grid-cols-5 gap-3 animate-fade-in">
      {results.map((result, i) => (
        <div
          key={result.image_id}
          className="animate-slide-up"
          style={{ animationDelay: `${i * 30}ms`, animationFillMode: 'both' }}
        >
          <ImageCard
            result={result}
            query={query}
            onOpenHeatmap={onOpenHeatmap}
            onSimilarSearch={onSimilarSearch}
          />
        </div>
      ))}
    </div>
  )
}
