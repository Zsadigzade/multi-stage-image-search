// Browser half of scripts/measure_browser_image_encoder.py. Paste into the console of the
// static site served on http://localhost:4173/image-search-demo/ with
// frontend/src/lib/dinoPreprocess.js copied to check/dinoPreprocess.js, and
// `measure_browser_image_encoder.py receive` running. It posts raw results per arm;
// `score` applies the rule. Progress is on window.__dino.
//
// Run 2. The path is the one services/pagesApi.js takes: createImageBitmap with no EXIF
// rotation or colour conversion, lib/dinoPreprocess.js, the pixel tensor straight into
// AutoModel on wasm, CLS token or patch tokens of last_hidden_state. Run 1 used the
// library's processor on a RawImage, and its resize is what failed.
window.__dino = { status: 'starting', arm: null, done: 0 }
;(async () => {
  const T = await import('https://cdn.jsdelivr.net/npm/@huggingface/transformers@3.8.1')
  const base = '/image-search-demo/'
  const { preprocess } = await import(`${base}check/dinoPreprocess.js`)
  const manifest = await fetch(`${base}index/manifest.json`).then((r) => r.json())
  const { ids } = manifest
  const dim = manifest.image_dim
  const vectors = new Float32Array(await fetch(`${base}index/dinov2.f32`).then((r) => r.arrayBuffer()))
  const expected = await fetch(`${base}check/dinov2-expected.json`).then((r) => r.json())

  const unit = (values) => {
    const norm = Math.hypot(...values)
    return values.map((v) => v / norm)
  }
  const decode = async (filename) => {
    const blob = await fetch(`${base}thumbnails/${filename}`).then((r) => r.blob())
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
    return { width: bitmap.width, height: bitmap.height, data }
  }
  const tokensOf = async (model, filename) => {
    const { data, dims } = preprocess(await decode(filename))
    const { last_hidden_state: hidden } = await model({ pixel_values: new T.Tensor('float32', data, dims) })
    return hidden
  }

  for (const arm of ['quantized', 'fp16', 'fp32']) {
    const dtype = arm === 'quantized' ? 'q8' : arm
    Object.assign(window.__dino, { arm, done: 0 })
    const model = await T.AutoModel.from_pretrained('Xenova/dinov2-base', { dtype, device: 'wasm' })

    const queries = []
    const started = performance.now()
    for (const q of expected.queries) {
      const hidden = await tokensOf(model, q.filename)
      const cls = unit(Array.from(hidden.data.slice(0, dim)))
      const scores = new Float32Array(ids.length)
      for (let r = 0; r < ids.length; r += 1) {
        let s = 0
        for (let c = 0; c < dim; c += 1) s += vectors[r * dim + c] * cls[c]
        scores[r] = s
      }
      const top10 = Array.from(scores.keys())
        .sort((a, b) => scores[b] - scores[a])
        .map((i) => ids[i])
        .filter((id) => id !== q.id)
        .slice(0, 10)
      queries.push({ id: q.id, top10, embedding: cls })
      window.__dino.done += 1
    }
    const msPerImage = (performance.now() - started) / expected.queries.length

    const maps = []
    for (const m of expected.maps) {
      const reference = queries.find((x) => x.id === m.query).embedding
      const hidden = await tokensOf(model, m.result_filename)
      const patches = hidden.dims[1] - 1
      const similarity = []
      for (let p = 0; p < patches; p += 1) {
        const offset = (p + 1) * dim
        const tokenUnit = unit(Array.from(hidden.data.slice(offset, offset + dim)))
        similarity.push(tokenUnit.reduce((s, v, c) => s + v * reference[c], 0))
      }
      const mean = similarity.reduce((s, v) => s + v, 0) / patches
      maps.push({ query: m.query, result: m.result, map: similarity.map((v) => v - mean) })
    }

    await fetch('http://localhost:8765/', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ arm, ms_per_image: msPerImage, queries, maps }),
    })
    await model.dispose?.()
  }
  window.__dino.status = 'done'
})().catch((error) => {
  window.__dino.status = `error: ${String(error?.message ?? error).slice(0, 300)}`
})
