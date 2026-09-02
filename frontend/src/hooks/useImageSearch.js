import { useState, useCallback } from 'react'
import { useQuery } from '@tanstack/react-query'
import { searchText, searchImage, searchImageUrl, searchSimilar } from '../services/api'
import { MODES, buildSearchQueryKey, canSearch, looksLikeImageUrl } from '../lib/search'

export default function useImageSearch() {
  const [textQuery, setTextQuery] = useState('')
  const [imageFile, setImageFile] = useState(null)
  const [imageUrl, setImageUrl] = useState(null)
  const [similarToId, setSimilarToId] = useState(null)
  const [previewUrl, setPreviewUrl] = useState(null)
  const [searchMode, setSearchMode] = useState(MODES.TEXT)
  const [pool, setPool] = useState(null)
  const [topK, setTopK] = useState(24)
  const [triggered, setTriggered] = useState(false)
  const [autoSwitchedFrom, setAutoSwitchedFrom] = useState(null)
  const [showBreakdown, setShowBreakdown] = useState(false)

  const searchState = { mode: searchMode, textQuery, imageFile, imageUrl, similarToId, topK, pool }

  const query = useQuery({
    queryKey: buildSearchQueryKey(searchState),
    queryFn: () => {
      switch (searchMode) {
        case MODES.SIMILAR:
          return searchSimilar(similarToId, topK, pool)
        case MODES.URL:
          return searchImageUrl(imageUrl, topK, pool)
        case MODES.UPLOAD:
          return searchImage(imageFile, topK, pool)
        default:
          return searchText(textQuery, topK, pool)
      }
    },
    enabled: triggered && canSearch(searchState),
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

  const searchByText = useCallback((raw) => {
    const trimmed = raw.trim()

    if (looksLikeImageUrl(trimmed)) {
      resetQueryInputs()
      setImageUrl(trimmed)
      setPreviewUrl(trimmed)
      setAutoSwitchedFrom(trimmed)
      setSearchMode(MODES.URL)
      setTextQuery('')
      setTriggered(true)
      return
    }

    resetQueryInputs()
    setPreviewUrl(null)
    setTextQuery(trimmed)
    setSearchMode(MODES.TEXT)
    setTriggered(true)
  }, [resetQueryInputs])

  const searchAsTextInstead = useCallback(() => {
    const pending = autoSwitchedFrom
    resetQueryInputs()
    setPreviewUrl(null)
    setTextQuery(pending)
    setSearchMode(MODES.TEXT)
    setTriggered(true)
  }, [autoSwitchedFrom, resetQueryInputs])

  const searchByUpload = useCallback((file, objectUrl) => {
    resetQueryInputs()
    setImageFile(file)
    setPreviewUrl(objectUrl)
    setSearchMode(MODES.UPLOAD)
    setTextQuery('')
    setTriggered(true)
  }, [resetQueryInputs])

  const searchBySimilarity = useCallback((result) => {
    resetQueryInputs()
    setSimilarToId(result.image_id)
    setPreviewUrl(result.thumbnail_url)
    setSearchMode(MODES.SIMILAR)
    setTextQuery('')
    setTriggered(true)
  }, [resetQueryInputs])

  const clear = useCallback(() => {
    resetQueryInputs()
    setTextQuery('')
    setPreviewUrl(null)
    setSearchMode(MODES.TEXT)
    setTriggered(false)
  }, [resetQueryInputs])

  return {
    searchState,
    searchMode,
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
    searchByText,
    searchByUpload,
    searchBySimilarity,
    searchAsTextInstead,
    clear,
  }
}
