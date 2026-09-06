import ImageCard from './ImageCard'

export default function ResultsGrid({
  results,
  query,
  scoreScale,
  onOpenPreview,
  onOpenHeatmap,
  onSimilarSearch,
}) {
  return (
    <div
      className="grid grid-cols-2 sm:grid-cols-3 md:grid-cols-4 lg:grid-cols-5
                 gap-x-5 gap-y-6 animate-fade-in"
    >
      {results.map((result, i) => (
        <ImageCard
          key={result.image_id}
          result={result}
          rank={i + 1}
          query={query}
          scoreScale={scoreScale}
          onOpenPreview={(r) => onOpenPreview(r, i)}
          onOpenHeatmap={(r) => onOpenHeatmap(r, i)}
          onSimilarSearch={onSimilarSearch}
        />
      ))}
    </div>
  )
}
