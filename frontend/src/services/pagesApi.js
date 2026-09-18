import { preprocess } from '../lib/dinoPreprocess'
import { decodeFloat16 } from '../lib/float16'
import { createModelStatus, modelLabel } from '../lib/modelStatus'
import { createBrowserApi } from './browserApi'

const BASE = import.meta.env.BASE_URL

const modelStatus = createModelStatus()
const progress_callback = (event) => modelStatus.report(event)

export const subscribeModelStatus = modelStatus.subscribe
export const modelStatusSnapshot = modelStatus.snapshot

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
    imageOrientation: 'none',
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
  const [meta, buffer] = await Promise.all([manifest(), fetchBinary('index/clip.f32')])
  const vectors = new Float32Array(buffer)
  if (vectors.length !== meta.ids.length * meta.dim) {
    throw new Error(`index/clip.f32 holds ${vectors.length} values, expected ${meta.ids.length} x ${meta.dim}`)
  }
  return { ...meta, vectors }
}

async function loadImageIndex() {
  const meta = await manifest()
  if (!meta.image_dim) return null
  const imageVectors = new Float32Array(await fetchBinary('index/dinov2.f32'))
  if (imageVectors.length !== meta.ids.length * meta.image_dim) {
    throw new Error(`index/dinov2.f32 holds ${imageVectors.length} values, expected ${meta.ids.length} x ${meta.image_dim}`)
  }
  return { imageVectors, imageDim: meta.image_dim }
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
      AutoTokenizer.from_pretrained(repo, { progress_callback }),
      CLIPTextModelWithProjection.from_pretrained(repo, { dtype, device: 'wasm', progress_callback }),
    ])
    return { tokenizer, model }
  })()
  encoderPromise.catch(() => {
    encoderPromise = null
  })
  return encoderPromise
}

function refused(detail) {
  const error = new Error(detail)
  error.response = { status: 501, data: { detail } }
  return error
}

let imageEncoderPromise = null
let imageEncoderLoaded = false

// Loaded only when the manifest names an image encoder, which export_pages.py writes
// only when reports/metrics/runs/browser-image-encoder.json adopted one.
function imageEncoder() {
  imageEncoderPromise ??= (async () => {
    const meta = await manifest()
    if (!meta.image_encoder) {
      throw refused('Image queries are not available in the browser demo. Run RUN_ME.bat for the full system.')
    }
    const { AutoModel, Tensor } = await import('@huggingface/transformers')
    const { repo, dtype } = meta.image_encoder
    const model = await AutoModel.from_pretrained(repo, { dtype, device: 'wasm', progress_callback })
    imageEncoderLoaded = true
    return { model, Tensor, heatmap: Boolean(meta.image_encoder.heatmap) }
  })()
  imageEncoderPromise.catch((error) => {
    if (!error?.response) imageEncoderPromise = null
  })
  return imageEncoderPromise
}

// The path scripts/measure_browser_image_encoder.js measured: decoded as the backend's
// PIL does, preprocessed by the port of the backend's processor (lib/dinoPreprocess.js,
// not the library's own resize, which run 1 showed differs), then the CLS token or the
// patch tokens of last_hidden_state.
async function hiddenStates(source) {
  const { model, Tensor } = await imageEncoder()
  let blob = source
  if (typeof source === 'string') {
    const response = await fetch(source)
    if (!response.ok) {
      throw Object.assign(new Error(`HTTP ${response.status}`), { status: response.status })
    }
    blob = await response.blob()
  }
  const { data, dims } = preprocess(await decodeImage(blob))
  const { last_hidden_state: hidden } = await model({ pixel_values: new Tensor('float32', data, dims) })
  return hidden
}

async function encodeImage(source) {
  const hidden = await hiddenStates(source)
  const dim = hidden.dims[2]
  const cls = Float32Array.from(hidden.data.slice(0, dim))
  const norm = Math.hypot(...cls)
  return cls.map((v) => v / norm)
}

async function loadPatchTokens(imageId) {
  const { heatmap } = await imageEncoder()
  if (!heatmap) {
    throw refused('The image-query heatmap is not available in the browser demo. Run RUN_ME.bat for the full system.')
  }
  const meta = await manifest()
  filenameById ??= new Map(meta.ids.map((id, i) => [id, meta.filenames[i]]))
  const filename = filenameById.get(imageId)
  if (!filename) {
    const error = new Error(`${imageId} is not in the index`)
    error.status = 404
    throw error
  }
  const hidden = await hiddenStates(new URL(`${BASE}thumbnails/${filename}`, window.location.href).href)
  const dim = hidden.dims[2]
  return { tokens: Float32Array.from(hidden.data.slice(dim)), dim }
}

async function encodeText(query) {
  const { tokenizer, model } = await encoder()
  const inputs = tokenizer([query], { padding: true, truncation: true })
  const { text_embeds: embeds } = await model(inputs)
  const values = Float32Array.from(embeds.data)
  const norm = Math.hypot(...values)
  return values.map((v) => v / norm)
}

// Where transformers.js 3.8.1 fetches the image model from, and the key it caches it
// under: env.remoteHost, the default revision, and 'model' plus the dtype suffix.
function imageModelUrl({ repo, dtype }) {
  return `https://huggingface.co/${repo}/resolve/main/onnx/model_${dtype}.onnx`
}

// The image-query map runs DINOv2 on the result. After a similar search nothing else on
// the page has needed that model, so a preview asks before downloading it, and says how
// big it is. null means drawing the map downloads nothing.
export async function heatmapDownload(queryRef) {
  if (!queryRef || imageEncoderLoaded) return null
  const { image_encoder: encoder } = await manifest()
  if (!encoder?.heatmap) return null
  const url = imageModelUrl(encoder)
  try {
    if (await (await caches.open('transformers-cache')).match(url)) return null
  } catch {
    // No Cache Storage (a private window): the model cannot be held, so it downloads.
  }
  let bytes = null
  try {
    const response = await fetch(url, { method: 'HEAD' })
    bytes = Number(response.headers.get('content-length')) || null
  } catch {
    // The size is a courtesy; the question is asked either way.
  }
  return { label: modelLabel(encoder.repo), bytes }
}

const api = createBrowserApi({
  loadManifest: manifest,
  loadIndex,
  loadImageIndex,
  encodeText,
  loadSaliencyBasis,
  loadPixels,
  encodeJpeg,
  encodeImage,
  loadPatchTokens,
  baseUrl: BASE,
})

export const {
  retrieveText,
  retrieveImage,
  retrieveImageUrl,
  retrieveSimilar,
  getHeatmap,
  getStats,
  getHealth,
} = api
