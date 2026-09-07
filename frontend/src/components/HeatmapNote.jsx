const DINO = 'dinov2-patch-similarity'
const CLIP_CONDITIONAL = 'clip-query-conditional'
const CLIP_PATCH_SIMILARITY = 'clip-patch-similarity'
const CLIP_UNCONDITIONAL = 'clip-unconditional'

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
  [CLIP_PATCH_SIMILARITY]:
    'Grad-CAM could not read a gradient for this image, so this map is the plain ' +
    "similarity between each patch's embedding and your query's. It is still " +
    'conditioned on what you typed, but it is not the method the hit rates below were ' +
    'measured on, and it has no measurement of its own.',
  [CLIP_UNCONDITIONAL]:
    'This map is not conditioned on your query. It shows where the model attends in ' +
    'this image on its own, so the same image produces the same map for every search. ' +
    'It is measured at 51.0% against a 50.4% random-patch control on large objects -- ' +
    'a random patch -- so read it as a property of the picture, not as an answer.',
  fallback:
    'This map is not conditioned on your query. It shows where the model attends in ' +
    'this image on its own, so the same image produces the same map for every search. ' +
    'Read it as a property of the picture, not as an answer to what you asked.',
}

// An unconditional map is a different map with its own measurement, and a bad one:
// 51.0% against a 50.4% random-patch control on large objects. Falling through to the
// text entry printed the query-conditional method and its 17.5/59.0/80.5 hit rates
// beside a map that does not depend on the query at all.
export function entryFor(stats, method) {
  if (!stats?.heatmap) return null
  if (method === DINO) return stats.heatmap.image
  if (method === CLIP_PATCH_SIMILARITY) return stats.heatmap.patch_similarity ?? null
  if (method === CLIP_UNCONDITIONAL) return stats.heatmap.unconditional ?? null
  return stats.heatmap.text
}

function Localisation({ entry }) {
  const localisation = entry?.localisation
  if (!localisation?.strata) {
    return (
      <p className="text-[11px] text-graphite-500" data-testid="heatmap-unmeasured">
        This map has no measured localisation yet, so no hit rate is quoted for it.
      </p>
    )
  }

  const named = ['small', 'medium', 'large'].filter((name) => localisation.strata[name])

  const strata = named
    .map((name) => {
      const row = localisation.strata[name]
      const hit = (row.hit_rate * 100).toFixed(0)
      const control = (row.control * 100).toFixed(1)
      return `${name} ${hit}% against ${control}% by chance`
    })
    .join(', ')

  // Counted from the payload, not written here. This line said "1200 COCO objects"
  // while the figures beside it come from the reporting half, 600. A sentence that
  // names a sample size is a claim about the measurement it is quoting.
  const objects = named.reduce((total, name) => total + (localisation.strata[name].n ?? 0), 0)

  return (
    <p className="text-micro text-graphite-500" data-testid="heatmap-localisation">
      Measured over {objects.toLocaleString()} COCO objects: {strata}.
    </p>
  )
}

export default function HeatmapNote({ heatmap, stats }) {
  const method = heatmap?.method
  const entry = entryFor(stats, method)

  if (heatmap?.localised === false) {
    return (
      <p data-testid="heatmap-not-localised" className="text-signal">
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
        <p className="measure text-micro text-graphite-500" data-testid="heatmap-method-line">
          {heatmap?.model ?? entry.model} computes {entry.method}
          {typeof depth === 'number' && ` at ${Math.round(depth * 100)}% of its depth`}
          {grid && `, over a ${grid[0]}×${grid[1]} patch grid`}
        </p>
      )}
      <Localisation entry={entry} />
    </>
  )
}
