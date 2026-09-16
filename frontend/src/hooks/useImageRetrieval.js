import { useState, useCallback } from 'react'
import { useQuery } from '@tanstack/react-query'
import { retrieveText, retrieveImage, retrieveImageUrl, retrieveSimilar } from '../services/api'
import { MODES, buildRetrievalQueryKey, canRetrieve, looksLikeImageUrl } from '../lib/retrieval'

export default function useImageRetrieval() {
  const [textQuery, setTextQuery] = useState('')
  const [imageFile, setImageFile] = useState(null)
  const [imageUrl, setImageUrl] = useState(null)
  const [similarToId, setSimilarToId] = useState(null)
  const [previewUrl, setPreviewUrl] = useState(null)
  const [retrievalMode, setRetrievalMode] = useState(MODES.TEXT)
  const [pool, setPool] = useState(null)
  const [topK, setTopK] = useState(24)
  const [triggered, setTriggered] = useState(false)
  const [autoSwitchedFrom, setAutoSwitchedFrom] = useState(null)
  const [showBreakdown, setShowBreakdown] = useState(false)

  const retrievalState = { mode: retrievalMode, textQuery, imageFile, imageUrl, similarToId, topK, pool }

  const query = useQuery({
    queryKey: buildRetrievalQueryKey(retrievalState),
    queryFn: () => {
      switch (retrievalMode) {
        case MODES.SIMILAR:
          return retrieveSimilar(similarToId, topK, pool)
        case MODES.URL:
          return retrieveImageUrl(imageUrl, topK, pool)
        case MODES.UPLOAD:
          return retrieveImage(imageFile, topK, pool)
        default:
          return retrieveText(textQuery, topK, pool)
      }
    },
    enabled: triggered && canRetrieve(retrievalState),
    staleTime: 1000 * 60,
    retry: false,
  })

  const resetQueryInputs = useCallback(() => {
    setImageFile(null)
    setImageUrl(null)
    setSimilarToId(null)
    setAutoSwitchedFrom(null)
    setShowBreakdown(false)
  }, [])

  const retrieveByText = useCallback((raw) => {
    const trimmed = raw.trim()

    if (looksLikeImageUrl(trimmed)) {
      resetQueryInputs()
      setImageUrl(trimmed)
      setPreviewUrl(trimmed)
      setAutoSwitchedFrom(trimmed)
      setRetrievalMode(MODES.URL)
      setTextQuery('')
      setTriggered(true)
      return
    }

    resetQueryInputs()
    setPreviewUrl(null)
    setTextQuery(trimmed)
    setRetrievalMode(MODES.TEXT)
    setTriggered(true)
  }, [resetQueryInputs])

  const retrieveAsTextInstead = useCallback(() => {
    const pending = autoSwitchedFrom
    resetQueryInputs()
    setPreviewUrl(null)
    setTextQuery(pending)
    setRetrievalMode(MODES.TEXT)
    setTriggered(true)
  }, [autoSwitchedFrom, resetQueryInputs])

  const retrieveByUpload = useCallback((file, objectUrl) => {
    resetQueryInputs()
    setImageFile(file)
    setPreviewUrl(objectUrl)
    setRetrievalMode(MODES.UPLOAD)
    setTextQuery('')
    setTriggered(true)
  }, [resetQueryInputs])

  const retrieveBySimilarity = useCallback((result) => {
    resetQueryInputs()
    setSimilarToId(result.image_id)
    setPreviewUrl(result.thumbnail_url)
    setRetrievalMode(MODES.SIMILAR)
    setTextQuery('')
    setTriggered(true)
  }, [resetQueryInputs])

  const clear = useCallback(() => {
    resetQueryInputs()
    setTextQuery('')
    setPreviewUrl(null)
    setRetrievalMode(MODES.TEXT)
    setTriggered(false)
  }, [resetQueryInputs])

  return {
    retrievalState,
    retrievalMode,
    textQuery,
    previewUrl,
    autoSwitchedFrom,
    triggered,
    topK,
    setTopK,
    pool,
    setPool,
    showBreakdown,
    setShowBreakdown,
    results: query.data,
    isLoading: query.isLoading,
    isError: query.isError,
    error: query.error,
    retrieveByText,
    retrieveByUpload,
    retrieveBySimilarity,
    retrieveAsTextInstead,
    clear,
  }
}
