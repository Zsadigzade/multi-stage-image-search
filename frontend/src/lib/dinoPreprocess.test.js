import { createHash } from 'node:crypto'
import { describe, expect, it } from 'vitest'
import fixtures from './__fixtures__/dino-preprocess.json'
import { centreCrop, preprocess, resizeShortestEdge } from './dinoPreprocess'

// scripts/export_preprocess_fixtures.py draws the same formula.
function syntheticImage(width, height) {
  const data = new Uint8ClampedArray(width * height * 3)
  for (let y = 0; y < height; y += 1) {
    for (let x = 0; x < width; x += 1) {
      const i = (y * width + x) * 3
      data[i] = (x * 5 + y * 3) % 256
      data[i + 1] = (x * 2 + y * 7 + 60) % 256
      data[i + 2] = (x * x + y * 11) % 256
    }
  }
  return { width, height, data }
}

describe.each(fixtures.cases)('$width x $height', (c) => {
  it("crops exactly the pixels the backend's processor feeds DINOv2", () => {
    const crop = centreCrop(resizeShortestEdge(syntheticImage(c.width, c.height), 256), 224)

    expect([crop.width, crop.height]).toEqual([224, 224])
    expect(createHash('sha256').update(crop.data).digest('hex')).toBe(c.crop_sha256)
  })

  it('normalises them to the same values, channels first', () => {
    const { data, dims } = preprocess(syntheticImage(c.width, c.height))

    expect(dims).toEqual([1, 3, 224, 224])
    for (const [channel, y, x, value] of c.samples) {
      expect(data[channel * 224 * 224 + y * 224 + x]).toBeCloseTo(value, 5)
    }
  })
})

describe('resize', () => {
  it('leaves an image whose shortest side is already the target untouched', () => {
    const image = syntheticImage(256, 300)
    expect(resizeShortestEdge(image, 256)).toBe(image)
  })
})
