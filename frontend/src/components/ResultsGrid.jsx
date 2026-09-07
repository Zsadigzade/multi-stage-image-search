import ImageCard from "./ImageCard";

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
                 gap-x-4 gap-y-6"
    >
      {results.map((result, i) => (
        <div
          key={result.image_id}
          className="animate-rise"
          // Capped at twelve steps: a 40 ms stagger over a hundred results would make
          // the last one arrive four seconds late.
          style={{ animationDelay: `${Math.min(i, 12) * 25}ms` }}
        >
          <ImageCard
            result={result}
            rank={i + 1}
            query={query}
            scoreScale={scoreScale}
            onOpenPreview={(r) => onOpenPreview(r, i)}
            onOpenHeatmap={(r) => onOpenHeatmap(r, i)}
            onSimilarSearch={onSimilarSearch}
          />
        </div>
      ))}
    </div>
  );
}
