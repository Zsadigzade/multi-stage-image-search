import { decodeFloat16 } from '../lib/float16'
import { createBrowserApi } from './browserApi'

const BASE = import.meta.env.BASE_URL

async function fetchBinary(path) {
  const response = await fetch(`${BASE}${path}`)
  if (!response.ok) {
    const error = new Error(`${path}: HTTP ${response.status}`)
    error.status = response.status
    throw error
  }
  return response.arrayBuffer()
}

async function loadSaliencyBasis(imageId) {
  return decodeFloat16(await fetchBinary(`maps/clip/${encodeURIComponent(imageId)}.f16`))
}

// The pixels as decoded, with no colour management: the backend's PIL decode applies
// none, and a converted picture is a different input to the renderer.
async function decodeImage(blob) {
  const bitmap = await createImageBitmap(blob, {
    colorSpaceConversion: 'none',
    premultiplyAlpha: 'none',
  })
  const canvas = document.createElement('canvas')
  canvas.width = bitmap.width
  canvas.height = bitmap.height
  const context = canvas.getContext('2d', { willReadFrequently: true })
  context.drawImage(bitmap, 0, 0)
  const rgba = context.getImageData(0, 0, bitmap.width, bitmap.height).data
  const data = new Uint8ClampedArray(bitmap.width * bitmap.height * 3)
  for (let i = 0, j = 0; i < rgba.length; i += 4, j += 3) {
    data[j] = rgba[i]
    data[j + 1] = rgba[i + 1]
    data[j + 2] = rgba[i + 2]
  }
  bitmap.close()
  return { width: canvas.width, height: canvas.height, data }
}

let filenameById = null

async function loadPixels(imageId) {
  const meta = await manifest()
  filenameById ??= new Map(meta.ids.map((id, i) => [id, meta.filenames[i]]))
  const filename = filenameById.get(imageId)
  if (!filename) {
    const error = new Error(`${imageId} is not in the index`)
    error.status = 404
    throw error
  }
  const bytes = await fetchBinary(`thumbnails/${filename}`)
  return decodeImage(new Blob([bytes], { type: 'image/jpeg' }))
}

async function encodeJpeg({ width, height, data }) {
  const canvas = document.createElement('canvas')
  canvas.width = width
  canvas.height = height
  const context = canvas.getContext('2d')
  const rgba = new ImageData(width, height)
  for (let i = 0, j = 0; j < data.length; i += 4, j += 3) {
    rgba.data[i] = data[j]
    rgba.data[i + 1] = data[j + 1]
    rgba.data[i + 2] = data[j + 2]
    rgba.data[i + 3] = 255
  }
  context.putImageData(rgba, 0, 0)
  return canvas.toDataURL('image/jpeg', 0.88).split(',')[1]
}

let manifestPromise = null
let encoderPromise = null

function manifest() {
  manifestPromise ??= fetch(`${BASE}index/manifest.json`).then((response) => {
    if (!response.ok) throw new Error(`index/manifest.json: HTTP ${response.status}`)
    return response.json()
  })
  return manifestPromise
}

async function loadIndex() {
  const [meta, buffer] = await Promise.all([
    manifest(),
    fetch(`${BASE}index/clip.f32`).then((response) => {
      if (!response.ok) throw new Error(`index/clip.f32: HTTP ${response.status}`)
      return response.arrayBuffer()
    }),
  ])
  const vectors = new Float32Array(buffer)
  if (vectors.length !== meta.ids.length * meta.dim) {
    throw new Error(`index/clip.f32 holds ${vectors.length} values, expected ${meta.ids.length} x ${meta.dim}`)
  }
  return { ...meta, vectors }
}

// The dtype comes from the manifest, which takes it from the measured run. The
// library's own browser default is the 8-bit export, which agreed with PyTorch on
// the top result for 41.5 % of phrase queries.
function encoder() {
  encoderPromise ??= (async () => {
    const [{ AutoTokenizer, CLIPTextModelWithProjection }, meta] = await Promise.all([
      import('@huggingface/transformers'),
      manifest(),
    ])
    const { repo, dtype } = meta.text_encoder
    const [tokenizer, model] = await Promise.all([
      AutoTokenizer.from_pretrained(repo),
      CLIPTextModelWithProjection.from_pretrained(repo, { dtype, device: 'wasm' }),
    ])
    return { tokenizer, model }
  })()
  encoderPromise.catch(() => {
    encoderPromise = null
  })
  return encoderPromise
}

async function encodeText(query) {
  const { tokenizer, model } = await encoder()
  const inputs = tokenizer([query], { padding: true, truncation: true })
  const { text_embeds: embeds } = await model(inputs)
  const values = Float32Array.from(embeds.data)
  const norm = Math.hypot(...values)
  return values.map((v) => v / norm)
}

const api = createBrowserApi({
  loadIndex,
  encodeText,
  loadSaliencyBasis,
  loadPixels,
  encodeJpeg,
  baseUrl: BASE,
})

encoder().catch(() => {})

export const {
  searchText,
  searchImage,
  searchImageUrl,
  searchSimilar,
  getHeatmap,
  getStats,
  getHealth,
} = api
