import { createBrowserApi } from './browserApi'

const BASE = import.meta.env.BASE_URL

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

const api = createBrowserApi({ loadIndex, encodeText, baseUrl: BASE })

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
