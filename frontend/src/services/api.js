import axios from 'axios'

const BASE = '/api'

const client = axios.create({ baseURL: BASE })

export async function retrieveText(query, topK, pool) {
  const { data } = await client.post('/retrieve/text', { query, top_k: topK, pool })
  return data
}

export async function retrieveImage(file, topK, pool) {
  const form = new FormData()
  form.append('file', file)
  const { data } = await client.post('/retrieve/image', form, {
    headers: { 'Content-Type': 'multipart/form-data' },
    params: { ...(topK ? { top_k: topK } : {}), ...(pool ? { pool } : {}) },
  })
  return data
}

export async function retrieveImageUrl(url, topK, pool) {
  const { data } = await client.post('/retrieve/image_url', { url, top_k: topK, pool })
  return data
}

export async function retrieveSimilar(imageId, topK, pool) {
  const { data } = await client.get(`/similar/${encodeURIComponent(imageId)}`, {
    params: { ...(topK ? { top_k: topK } : {}), ...(pool ? { pool } : {}) },
  })
  return data
}

export async function getHeatmap(imageId, query, queryRef) {
  const { data } = await client.get(`/images/${imageId}/heatmap`, {
    params: { query, ...(queryRef ? { query_ref: queryRef } : {}) },
  })
  return data
}

// The backend draws every map with models it already holds, so no heatmap waits on a
// download. services/pagesApi.js answers for the static demo.
export async function heatmapDownload() {
  return null
}

export async function getStats() {
  const { data } = await client.get('/stats')
  return data
}

// The backend loads its models before it answers, so there is never a download to report.
// services/pagesApi.js exports the real ones for the static demo.
const NO_DOWNLOADS = []

export function subscribeModelStatus() {
  return () => {}
}

export function modelStatusSnapshot() {
  return NO_DOWNLOADS
}

export async function getHealth() {
  const { data } = await client.get('/health')
  return data
}
