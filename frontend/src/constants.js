import { Type, Upload, Link2, Images } from 'lucide-react'
import { MODES } from './lib/retrieval'

export const RESULT_COUNTS = [10, 24, 50]

export const POOL_SIZES = [
  { value: null, label: '50 (default)' },
  { value: 100, label: '100' },
  { value: 200, label: '200' },
]

export const EXAMPLE_QUERIES = [
  { query: 'a red double decker bus', note: 'a single subject, which is what it handles best' },
  { query: 'giraffe', note: 'one noun, 86% of the top 10 are usually right' },
  { query: 'pizza on a wooden table', note: 'a scene, harder than one noun' },
  { query: 'a dog and a couch', note: 'two things at once, where it drops to about 15%' },
  { query: 'someone skiing downhill', note: 'an action rather than an object' },
  {
    query: 'a person welding metal',
    note: 'outside the 80 categories: no image here shows it, so you get the nearest ten',
  },
]

export const MODE_LABELS = {
  [MODES.TEXT]: { label: 'text query', Icon: Type },
  [MODES.UPLOAD]: { label: 'uploaded image', Icon: Upload },
  [MODES.URL]: { label: 'image URL', Icon: Link2 },
  [MODES.SIMILAR]: { label: 'similar to result', Icon: Images },
}
