import axios from 'axios'

const BASE = '/api'

const client = axios.create({ baseURL: BASE })

// ------------------------------------------------------------------
// Search
// ------------------------------------------------------------------

/** @param {string} query */
export async function searchText(query) {
  const { data } = await client.post('/search/text', { query, top_k: 10 })
  return data
}

/** @param {File} file */
export async function searchImage(file) {
  const form = new FormData()
  form.append('file', file)
  const { data } = await client.post('/search/image', form, {
    headers: { 'Content-Type': 'multipart/form-data' },
  })
  return data
}

/** @param {string} url */
export async function searchImageUrl(url) {
  const { data } = await client.post('/search/image_url', { url })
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
