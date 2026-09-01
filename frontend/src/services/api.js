import axios from 'axios'

const BASE = '/api'

const client = axios.create({ baseURL: BASE })

// topK and pool are optional everywhere. Left out, the server uses its own
// defaults -- which are the ones every number in reports/ was measured at.

export async function searchText(query, topK, pool) {
  const { data } = await client.post('/search/text', { query, top_k: topK, pool })
  return data
}

export async function searchImage(file, topK, pool) {
  const form = new FormData()
  form.append('file', file)
  // top_k goes in the URL here, because the body is already form data.
  const { data } = await client.post('/search/image', form, {
    headers: { 'Content-Type': 'multipart/form-data' },
    params: { ...(topK ? { top_k: topK } : {}), ...(pool ? { pool } : {}) },
  })
  return data
}

export async function searchImageUrl(url, topK, pool) {
  const { data } = await client.post('/search/image_url', { url, top_k: topK, pool })
  return data
}

// Find images like one that is already indexed. The server already has its
// embedding, so nothing has to be uploaded and no model has to run.
export async function searchSimilar(imageId, topK, pool) {
  const { data } = await client.get(`/similar/${encodeURIComponent(imageId)}`, {
    params: { ...(topK ? { top_k: topK } : {}), ...(pool ? { pool } : {}) },
  })
  return data
}

export async function getHeatmap(imageId, query) {
  const { data } = await client.get(`/images/${imageId}/heatmap`, {
    params: { query },
  })
  return data // { heatmap_base64, image_id }
}

export async function getStats() {
  const { data } = await client.get('/stats')
  return data
}

export async function getHealth() {
  const { data } = await client.get('/health')
  return data
}
