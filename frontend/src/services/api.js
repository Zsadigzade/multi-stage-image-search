import axios from 'axios'

const BASE = '/api'

const client = axios.create({ baseURL: BASE })

// ------------------------------------------------------------------
// Search
// ------------------------------------------------------------------

/**
 * @param {string} query
 * @param {number} [topK] - how many results to return; server default if omitted
 */
export async function searchText(query, topK) {
  const { data } = await client.post('/search/text', { query, top_k: topK })
  return data
}

/**
 * @param {File} file
 * @param {number} [topK]
 */
export async function searchImage(file, topK) {
  const form = new FormData()
  form.append('file', file)
  // top_k goes in the query string: the body is multipart form data.
  const { data } = await client.post('/search/image', form, {
    headers: { 'Content-Type': 'multipart/form-data' },
    params: topK ? { top_k: topK } : undefined,
  })
  return data
}

/**
 * @param {string} url
 * @param {number} [topK]
 */
export async function searchImageUrl(url, topK) {
  const { data } = await client.post('/search/image_url', { url, top_k: topK })
  return data
}

/**
 * Find images like one already in the index.
 *
 * Replaces the old approach of downloading the result's image into the browser
 * and re-uploading it: the server has the embedding already, so this costs one
 * Chroma lookup and no CLIP inference.
 *
 * @param {string} imageId
 * @param {number} [topK]
 */
export async function searchSimilar(imageId, topK) {
  const { data } = await client.get(`/similar/${encodeURIComponent(imageId)}`, {
    params: topK ? { top_k: topK } : undefined,
  })
  return data
}

// ------------------------------------------------------------------
// Heatmap
// ------------------------------------------------------------------

/**
 * @param {string} imageId
 * @param {string} query - the text query used to generate the heatmap
 */
export async function getHeatmap(imageId, query) {
  const { data } = await client.get(`/images/${imageId}/heatmap`, {
    params: { query },
  })
  return data  // { heatmap_base64: "...", image_id: "..." }
}

// ------------------------------------------------------------------
// Stats / health
// ------------------------------------------------------------------

export async function getStats() {
  const { data } = await client.get('/stats')
  return data
}

export async function getHealth() {
  const { data } = await client.get('/health')
  return data
}
