import { MODES } from '../lib/retrieval'

export default function ScoreNote({ mode, band, imageSpaceLabel }) {
  return (
    <p className="max-w-[72ch] text-micro leading-relaxed text-graphite-500" data-testid="score-note">
      The number on each card is a cosine similarity, not a percentage.{' '}
      {mode === MODES.TEXT
        ? 'Text matches span a narrow band whatever the query'
        : `Image matches are scored in the ${imageSpaceLabel} space, which is a different quantity from a text score`}
      {' '}— measured here as {band.floor.toFixed(2)} to{' '}
      {band.ceiling.toFixed(2)}. The bar shows where the score falls inside
      that range, not how confident the model is.
    </p>
  )
}
