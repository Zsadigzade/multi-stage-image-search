// DINOv2's input, as the backend's image processor builds it: shortest edge resized to
// 256 by torchvision's uint8 bicubic resize with antialiasing, centre-cropped to 224 with
// truncating offsets, normalised with the ImageNet statistics.
//
// transformers.js resizes with its own code, and that alone cost the first browser
// measurement 12 % of top results on images that needed resizing (0.99985 cosine on the
// ones that did not). The resize here is torchvision's fixed-point kernel, which a numpy
// emulation reproduced with zero differing values over 30 thumbnails; PIL's bicubic, the
// obvious stand-in, differs by up to two grey levels. Dependency-free on purpose: the
// measurement harness imports this exact file.

export const MEAN = [0.485, 0.456, 0.406]
export const STD = [0.229, 0.224, 0.225]

function cubic(x, a = -0.5) {
  const t = Math.abs(x)
  if (t < 1) return ((a + 2) * t - (a + 3)) * t * t + 1
  if (t < 2) return (((t - 5) * t + 8) * t - 4) * a
  return 0
}

function taps(inSize, outSize) {
  const scale = inSize / outSize
  const support = scale >= 1 ? 2 * scale : 2
  const invScale = scale >= 1 ? 1 / scale : 1
  const rows = []
  let maxWeight = 0
  for (let i = 0; i < outSize; i += 1) {
    const centre = scale * (i + 0.5)
    const min = Math.max(Math.trunc(centre - support + 0.5), 0)
    const max = Math.min(Math.trunc(centre + support + 0.5), inSize)
    const weights = []
    let total = 0
    for (let j = 0; j < max - min; j += 1) {
      const w = cubic((j + min - centre + 0.5) * invScale)
      weights.push(w)
      total += w
    }
    const normalised = weights.map((w) => w / total)
    for (const w of normalised) maxWeight = Math.max(maxWeight, w)
    rows.push({ min, weights: normalised })
  }

  let precision = 0
  while (precision < 22 && Math.trunc(0.5 + maxWeight * 2 ** (precision + 1)) < 2 ** 15) precision += 1
  const unit = 2 ** precision
  for (const row of rows) {
    row.fixed = row.weights.map((w) => (w >= 0 ? Math.floor(0.5 + w * unit) : Math.trunc(-0.5 + w * unit)))
  }
  return { rows, precision }
}

function convolve(image, horizontal, outSize) {
  const { width, height, data } = image
  const inSize = horizontal ? width : height
  const { rows, precision } = taps(inSize, outSize)
  const unit = 2 ** precision
  const half = 2 ** (precision - 1)
  const outW = horizontal ? outSize : width
  const outH = horizontal ? height : outSize
  const out = new Uint8ClampedArray(outW * outH * 3)

  const lines = horizontal ? height : width
  for (let line = 0; line < lines; line += 1) {
    for (let i = 0; i < outSize; i += 1) {
      const { min, fixed } = rows[i]
      for (let c = 0; c < 3; c += 1) {
        let acc = 0
        for (let k = 0; k < fixed.length; k += 1) {
          const src = horizontal ? (line * width + min + k) * 3 + c : ((min + k) * width + line) * 3 + c
          acc += fixed[k] * data[src]
        }
        const value = Math.min(255, Math.max(0, Math.floor((acc + half) / unit)))
        const dst = horizontal ? (line * outW + i) * 3 + c : (i * outW + line) * 3 + c
        out[dst] = value
      }
    }
  }
  return { width: outW, height: outH, data: out }
}

// image: { width, height, data } with data as RGB bytes, row-major.
export function resizeShortestEdge(image, size) {
  const { width, height } = image
  const [outW, outH] =
    width <= height ? [size, Math.trunc((size * height) / width)] : [Math.trunc((size * width) / height), size]
  let result = image
  if (outW !== width) result = convolve(result, true, outW)
  if (outH !== height) result = convolve(result, false, outH)
  return result
}

export function centreCrop(image, size) {
  const top = Math.trunc((image.height - size) / 2)
  const left = Math.trunc((image.width - size) / 2)
  const data = new Uint8ClampedArray(size * size * 3)
  for (let y = 0; y < size; y += 1) {
    const from = ((top + y) * image.width + left) * 3
    data.set(image.data.subarray(from, from + size * 3), y * size * 3)
  }
  return { width: size, height: size, data }
}

export function preprocess(image) {
  const crop = centreCrop(resizeShortestEdge(image, 256), 224)
  const plane = 224 * 224
  const data = new Float32Array(3 * plane)
  for (let c = 0; c < 3; c += 1) {
    const mean = Math.fround(MEAN[c] * 255)
    const std = Math.fround(STD[c] * 255)
    for (let p = 0; p < plane; p += 1) {
      data[c * plane + p] = Math.fround((crop.data[p * 3 + c] - mean) / std)
    }
  }
  return { data, dims: [1, 3, 224, 224] }
}
