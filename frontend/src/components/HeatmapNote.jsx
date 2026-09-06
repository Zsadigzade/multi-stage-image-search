const DINO = 'dinov2-patch-similarity'
const CLIP_CONDITIONAL = 'clip-query-conditional'

const COPY = {
  [DINO]:
    'Warmer colours mark the patches of this image whose features are closest to your ' +
    'query image, in the same space that ranked it. The overlay is conditioned on that ' +
    'query, so a different query image produces a different map. It covers only the ' +
    'centre crop the model was given, so the dimmed border was never an input.',
  [CLIP_CONDITIONAL]:
    "Warmer colours mark the regions that pushed this image's similarity to your query " +
    'up. The overlay is conditioned on the query text, so the same image produces a ' +
    'different map for a different query. It covers only the square crop CLIP was ' +
    'given, so the dimmed bands were never an input.',
  fallback:
    'This map is not conditioned on your query. It shows where the model attends in ' +
    'this image on its own, so the same image produces the same map for every search. ' +
    'Read it as a property of the picture, not as an answer to what you asked.',
}

export function entryFor(stats, method) {
  if (!stats?.heatmap) return null
  return method === DINO ? stats.heatmap.image : stats.heatmap.text
}

function Localisation({ entry }) {
  const localisation = entry?.localisation
  if (!localisation?.strata) {
    return (
      <p className="text-[11px] text-gray-600" data-testid="heatmap-unmeasured">
        This map has no measured localisation yet, so no hit rate is quoted for it.
      </p>
    )
  }

  const strata = ['small', 'medium', 'large']
    .filter((name) => localisation.strata[name])
    .map((name) => {
      const row = localisation.strata[name]
      const hit = (row.hit_rate * 100).toFixed(0)
      const control = (row.control * 100).toFixed(1)
      return `${name} ${hit}% vs ${control}% chance`
    })
    .join(' · ')

  return (
    <p className="text-[11px] text-gray-600" data-testid="heatmap-localisation">
      Measured on 1200 COCO objects: {strata}
    </p>
  )
}

export default function HeatmapNote({ heatmap, stats }) {
  const method = heatmap?.method
  const entry = entryFor(stats, method)

  if (heatmap?.localised === false) {
    return (
      <p data-testid="heatmap-not-localised" className="text-amber-500/80">
        {heatmap.reason}
      </p>
    )
  }

  const depth = entry?.depth_fraction
  const grid = entry?.patch_grid

  return (
    <>
      <p>{COPY[method] ?? COPY.fallback}</p>
      {entry && (
        <p className="font-mono text-[11px] text-gray-600" data-testid="heatmap-method-line">
          {entry.method}
          {typeof depth === 'number' && ` at ${Math.round(depth * 100)}% of ViT depth`}
          {grid && ` · ${grid[0]}×${grid[1]} patch grid, upscaled`}
          {heatmap?.model && ` · ${heatmap.model}`}
        </p>
      )}
      <Localisation entry={entry} />
    </>
  )
}
