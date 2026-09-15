// A port of backend/models/attention_viz.py:render_overlay, held to its pixels by
// heatmapRenderer.test.js against fixtures the Python renderer wrote. Twelve defects in
// this project lived in the drawing rather than the map, so the port is not allowed to
// be "close": every constant is the backend's, and the arithmetic follows numpy's
// float32 rules (Math.fround) and OpenCV's bicubic kernel, which is where two
// independently correct renderers would otherwise disagree.

const f = Math.fround

export const OUTSIDE_CROP_DIM = 0.85
export const CROP_EDGE_WIDTH = 2
export const CROP_EDGE_RGB = [0, 255, 0]
export const TOP_PATCHES = 3
export const MIN_CONCENTRATION = 1.5
export const DISPLAY_SIGMA = 0.5
export const DISPLAY_SHARE_CLAMP = [0.02, 0.5]
export const SPECKLE_MIN_SHARE = 0.016
export const OVERLAY_ALPHA = 0.9
export const COLORMAP_FLOOR = 96

export const GEOMETRIES = {
  'ViT-B/32': { grid: [7, 7], inputSize: 224, resizeShort: 224 },
  dinov2: { grid: [16, 16], inputSize: 224, resizeShort: 256 },
}

function buildColormap() {
  const stops = [
    [8, 24, 64],
    [20, 86, 180],
    [86, 170, 224],
    [250, 214, 92],
    [255, 190, 112],
  ]
  const positions = stops.map((_, i) => (i * 255) / (stops.length - 1))
  const table = []
  for (let x = 0; x < 256; x += 1) {
    let j = 0
    while (j < positions.length - 2 && x >= positions[j + 1]) j += 1
    table.push(
      [0, 1, 2].map((c) => {
        if (x >= positions[positions.length - 1]) return stops[stops.length - 1][c]
        const slope = (stops[j + 1][c] - stops[j][c]) / (positions[j + 1] - positions[j])
        return Math.trunc(slope * (x - positions[j]) + stops[j][c])
      }),
    )
  }
  return table
}

export const COLORMAP_RGB = buildColormap()

export function roundHalfEven(x) {
  const floor = Math.floor(x)
  const diff = x - floor
  if (diff < 0.5) return floor === 0 && x < 0 ? -0 : floor
  if (diff > 0.5) return floor + 1
  const even = floor % 2 === 0 ? floor : floor + 1
  return even === 0 && x < 0 ? -0 : even
}

// numpy's pairwise float32 sum, so a mean and a standard deviation land on the same
// float32 value the backend's threshold was computed from.
function pairwiseSum(values, start, n) {
  if (n < 8) {
    let res = 0
    for (let i = 0; i < n; i += 1) res = f(res + values[start + i])
    return res
  }
  if (n <= 128) {
    const r = []
    for (let k = 0; k < 8; k += 1) r.push(values[start + k])
    let i = 8
    for (; i < n - (n % 8); i += 8) {
      for (let k = 0; k < 8; k += 1) r[k] = f(r[k] + values[start + i + k])
    }
    let res = f(f(f(r[0] + r[1]) + f(r[2] + r[3])) + f(f(r[4] + r[5]) + f(r[6] + r[7])))
    for (; i < n; i += 1) res = f(res + values[start + i])
    return res
  }
  let half = Math.floor(n / 2)
  half -= half % 8
  return f(pairwiseSum(values, start, half) + pairwiseSum(values, start + half, n - half))
}

function float32Mean(values) {
  return f(pairwiseSum(values, 0, values.length) / values.length)
}

function float32Std(values, mean) {
  const squares = new Float32Array(values.length)
  for (let i = 0; i < values.length; i += 1) {
    const d = f(values[i] - mean)
    squares[i] = f(d * d)
  }
  return f(Math.sqrt(f(pairwiseSum(squares, 0, squares.length) / squares.length)))
}

function quantile(values, q) {
  const sorted = Float64Array.from(values).sort()
  const position = q * (sorted.length - 1)
  const below = Math.floor(position)
  const above = Math.min(below + 1, sorted.length - 1)
  const gamma = position - below
  return sorted[below] + gamma * (sorted[above] - sorted[below])
}

export function concentration(weights) {
  const clipped = Array.from(weights, (w) => Math.max(w, 0))
  const total = clipped.reduce((s, v) => s + v, 0)
  if (clipped.length === 0 || total <= 0) return 0
  const top = Math.min(TOP_PATCHES, clipped.length)
  const share = clipped
    .sort((a, b) => a - b)
    .slice(-top)
    .reduce((s, v) => s + v, 0) / total
  return share / (top / clipped.length)
}

export function isInformative(weights, minConcentration = MIN_CONCENTRATION) {
  return concentration(weights) >= minConcentration
}

export function displayScale(weights, sigma = DISPLAY_SIGMA, clamp = DISPLAY_SHARE_CLAMP) {
  const values = Float32Array.from(weights)
  const mean = float32Mean(values)
  let floor = f(mean + f(sigma * float32Std(values, mean)))

  const [low, high] = clamp
  const above = values.reduce((n, v) => n + (v > floor ? 1 : 0), 0)
  const share = above / values.length
  if (share < low) floor = quantile(values, 1 - low)
  else if (share > high) floor = quantile(values, 1 - high)

  const ceiling = values.reduce((m, v) => (v > m ? v : m), -Infinity)
  const out = new Float32Array(values.length)
  if (ceiling <= floor) return out
  const floor32 = f(floor)
  const span32 = f(ceiling - floor)
  for (let i = 0; i < values.length; i += 1) {
    out[i] = Math.min(1, Math.max(0, f(f(values[i] - floor32) / span32)))
  }
  return out
}

export function speckleMinPatches(grid, share = SPECKLE_MIN_SHARE) {
  return Math.max(1, roundHalfEven(share * grid[0] * grid[1]))
}

export function dropSpeckle(scaled, grid, minPatches = speckleMinPatches(grid)) {
  const [rows, cols] = grid
  const field = Float32Array.from(scaled)
  if (minPatches <= 1 || !field.some((v) => v > 0)) return field

  const labels = new Int32Array(field.length)
  const areas = [0]
  for (let start = 0; start < field.length; start += 1) {
    if (!(field[start] > 0) || labels[start]) continue
    const label = areas.length
    let area = 0
    const stack = [start]
    labels[start] = label
    while (stack.length) {
      const at = stack.pop()
      area += 1
      const r = Math.floor(at / cols)
      const c = at % cols
      // Eight neighbours: what the backend has always run. See the note in drop_speckle.
      for (let dr = -1; dr <= 1; dr += 1) {
        for (let dc = -1; dc <= 1; dc += 1) {
          const nr = r + dr
          const nc = c + dc
          if ((dr || dc) && nr >= 0 && nr < rows && nc >= 0 && nc < cols) {
            const n = nr * cols + nc
            if (field[n] > 0 && !labels[n]) {
              labels[n] = label
              stack.push(n)
            }
          }
        }
      }
    }
    areas.push(area)
  }

  let peak = 0
  for (let i = 1; i < field.length; i += 1) if (field[i] > field[peak]) peak = i
  const keep = areas.map((area) => area >= minPatches)
  keep[0] = false
  keep[labels[peak]] = true

  return field.map((v, i) => (keep[labels[i]] ? v : 0))
}

export function cropBox(width, height, inputSize = 224, resizeShort = inputSize) {
  const scale = resizeShort / Math.min(width, height)
  const left = (width * scale - inputSize) / 2 / scale
  const top = (height * scale - inputSize) / 2 / scale
  return [
    roundHalfEven(left),
    roundHalfEven(top),
    roundHalfEven(left + inputSize / scale),
    roundHalfEven(top + inputSize / scale),
  ]
}

function cubicCoefficients(x) {
  const A = f(-0.75)
  const x1 = f(x + 1)
  const c0 = f(f(f(f(f(f(A * x1) - f(5 * A)) * x1) + f(8 * A)) * x1) - f(4 * A))
  const c1 = f(f(f(f(f(A + 2) * x) - f(A + 3)) * x) * x + 1)
  const ox = f(1 - x)
  const c2 = f(f(f(f(f(A + 2) * ox) - f(A + 3)) * ox) * ox + 1)
  const c3 = f(f(f(1 - c0) - c1) - c2)
  return [c0, c1, c2, c3]
}

function cubicTaps(source, target) {
  const scale = 1 / (target / source)
  const taps = []
  for (let d = 0; d < target; d += 1) {
    const fx = f((d + 0.5) * scale - 0.5)
    const sx = Math.floor(fx)
    const index = [-1, 0, 1, 2].map((k) => Math.min(Math.max(sx + k, 0), source - 1))
    taps.push({ index, weight: cubicCoefficients(f(fx - sx)) })
  }
  return taps
}

// cv2.resize(..., interpolation=INTER_CUBIC) on a float32 map: separable, A = -0.75,
// half-pixel centres, edges replicated.
export function resizeCubic(values, rows, cols, width, height) {
  const across = cubicTaps(cols, width)
  const down = cubicTaps(rows, height)
  const horizontal = new Float32Array(rows * width)
  for (let r = 0; r < rows; r += 1) {
    for (let x = 0; x < width; x += 1) {
      const { index, weight } = across[x]
      let v = 0
      for (let k = 0; k < 4; k += 1) v = f(v + f(values[r * cols + index[k]] * weight[k]))
      horizontal[r * width + x] = v
    }
  }
  const out = new Float32Array(height * width)
  for (let y = 0; y < height; y += 1) {
    const { index, weight } = down[y]
    for (let x = 0; x < width; x += 1) {
      let v = 0
      for (let k = 0; k < 4; k += 1) v = f(v + f(horizontal[index[k] * width + x] * weight[k]))
      out[y * width + x] = v
    }
  }
  return out
}

function fitToGrid(weights, grid) {
  const expected = grid[0] * grid[1]
  if (weights.length === expected) return [weights, grid]
  const side = Math.floor(Math.sqrt(weights.length))
  if (side * side === weights.length) return [weights, [side, side]]
  const fitted = new Float32Array(expected)
  for (let i = 0; i < expected; i += 1) fitted[i] = weights[Math.min(i, weights.length - 1)]
  return [fitted, grid]
}

// image: { width, height, data } with data as RGB bytes, row-major. Returns RGB bytes.
export function renderOverlay(image, attention, geometry = GEOMETRIES['ViT-B/32']) {
  const [fitted, grid] = fitToGrid(Float32Array.from(attention), geometry.grid)
  const weights = dropSpeckle(displayScale(fitted), grid)
  const { width, height, data } = image
  const [left, top, right, bottom] = cropBox(width, height, geometry.inputSize, geometry.resizeShort)
  const cropW = right - left
  const cropH = bottom - top
  const heat = resizeCubic(weights, grid[0], grid[1], cropW, cropH)

  const dim = f(OUTSIDE_CROP_DIM)
  const alpha = f(OVERLAY_ALPHA)
  const blended = new Float32Array(width * height * 3)
  for (let i = 0; i < blended.length; i += 1) blended[i] = f(data[i] * dim)

  for (let y = 0; y < cropH; y += 1) {
    for (let x = 0; x < cropW; x += 1) {
      const h = Math.min(1, Math.max(0, heat[y * cropW + x]))
      const ramp = Math.trunc(f(COLORMAP_FLOOR + f(h * (255 - COLORMAP_FLOOR))))
      const colour = COLORMAP_RGB[ramp]
      const opacity = f(alpha * f(Math.sqrt(h)))
      const keep = f(1 - opacity)
      const at = ((top + y) * width + (left + x)) * 3
      for (let c = 0; c < 3; c += 1) {
        blended[at + c] = f(f(opacity * colour[c]) + f(keep * data[at + c]))
      }
    }
  }

  drawCropEdge(blended, width, height, [left, top, right, bottom])

  const out = new Uint8ClampedArray(blended.length)
  for (let i = 0; i < blended.length; i += 1) out[i] = Math.trunc(Math.min(255, Math.max(0, blended[i])))
  return out
}

function drawCropEdge(pixels, width, height, [left, top, right, bottom]) {
  if (left === 0 && top === 0 && right === width && bottom === height) return
  const edge = CROP_EDGE_WIDTH
  if (right - left <= 2 * edge || bottom - top <= 2 * edge) return
  const paint = (x, y) => {
    const at = (y * width + x) * 3
    pixels[at] = CROP_EDGE_RGB[0]
    pixels[at + 1] = CROP_EDGE_RGB[1]
    pixels[at + 2] = CROP_EDGE_RGB[2]
  }
  for (let y = top; y < bottom; y += 1) {
    for (let x = left; x < right; x += 1) {
      const onEdge = y < top + edge || y >= bottom - edge || x < left + edge || x >= right - edge
      if (onEdge) paint(x, y)
    }
  }
}
