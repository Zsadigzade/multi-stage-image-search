import { describe, expect, it } from 'vitest'
import fixtures from './__fixtures__/renderer.json'
import {
  COLORMAP_RGB,
  concentration,
  cropBox,
  dropSpeckle,
  displayScale,
  isInformative,
  renderOverlay,
  roundHalfEven,
} from './heatmapRenderer'

// scripts/export_renderer_fixtures.py draws the same formula.
function syntheticImage(width, height) {
  const data = new Uint8ClampedArray(width * height * 3)
  for (let y = 0; y < height; y += 1) {
    for (let x = 0; x < width; x += 1) {
      const i = (y * width + x) * 3
      data[i] = (x * 5 + y * 3) % 256
      data[i + 1] = (x * 2 + y * 7 + 60) % 256
      data[i + 2] = (x * x + y) % 256
    }
  }
  return { width, height, data }
}

function decode(b64) {
  return Uint8Array.from(atob(b64), (c) => c.charCodeAt(0))
}

const geometryOf = (c) => ({ grid: c.grid, inputSize: c.input_size, resizeShort: c.resize_short })

describe('renderer constants', () => {
  it('builds the colormap the backend paints with, entry for entry', () => {
    expect(COLORMAP_RGB).toEqual(fixtures.colormap_rgb)
  })

  it('rounds halves to even, as Python does', () => {
    expect([0.5, 1.5, 2.5, -0.5, 2.4, 2.6].map(roundHalfEven)).toEqual([0, 2, 2, -0, 2, 3])
  })
})

describe.each(fixtures.cases)('$name', (c) => {
  const weights = Float32Array.from(c.weights)

  it('gates the map exactly as the backend does', () => {
    expect(concentration(weights)).toBeCloseTo(c.concentration, 5)
    expect(isInformative(weights)).toBe(c.informative)
  })

  it('scales and de-speckles the map to the same display values', () => {
    const display = dropSpeckle(displayScale(weights), c.grid)
    expect(display).toHaveLength(c.display.length)
    display.forEach((v, i) => expect(v).toBeCloseTo(c.display[i], 5))
  })

  it('draws the same pixels, within one grey level of float rounding', () => {
    const expected = decode(c.pixels)
    const drawn = renderOverlay(syntheticImage(c.width, c.height), weights, geometryOf(c))

    expect(drawn.length).toBe(expected.length)
    let worst = 0
    let differing = 0
    for (let i = 0; i < expected.length; i += 1) {
      const d = Math.abs(drawn[i] - expected[i])
      if (d > worst) worst = d
      if (d) differing += 1
    }
    expect(worst).toBeLessThanOrEqual(1)
    expect(differing / expected.length).toBeLessThan(0.001)
  })
})

describe('speckle islands', () => {
  it('joins diagonal neighbours into one island, as the backend does', () => {
    const field = new Float32Array(49)
    ;[0, 8, 16].forEach((i) => {
      field[i] = 0.5
    })
    field[48] = 0.9

    const kept = dropSpeckle(field, [7, 7], 3)

    expect(Array.from(kept.slice(0, 17)).filter((v) => v > 0)).toHaveLength(3)
    expect(kept[48]).toBeCloseTo(0.9)
  })
})

describe('crop geometry', () => {
  it('matches the backend on a landscape thumbnail for both models', () => {
    expect(cropBox(256, 170, 224, 224)).toEqual([43, 0, 213, 170])
    expect(cropBox(256, 170, 224, 256)).toEqual([54, 11, 202, 159])
  })
})
