import { useState, useRef, useCallback, useEffect } from 'react'
import { Search, Upload, X, Image as ImageIcon } from 'lucide-react'
import clsx from 'clsx'
import { useId } from 'react'

/** Debounce hook */
function useDebounce(value, delay) {
  const [debounced, setDebounced] = useState(value)
  useEffect(() => {
    const id = setTimeout(() => setDebounced(value), delay)
    return () => clearTimeout(id)
  }, [value, delay])
  return debounced
}

export default function SearchBar({
  value,
  onTextSearch,
  onImageSearch,
  onClear,
  imagePreviewUrl,
  isLoading,
}) {
  const [inputValue, setInputValue] = useState(value || '')
  const debouncedValue = useDebounce(inputValue, 400)
  const fileInputRef = useRef(null)
  const cameraInputRef = useRef(null)
  const prevDebounced = useRef('')
  const [showCameraCapture, setShowCameraCapture] = useState(false)
  const videoRef = useRef(null)
  const canvasRef = useRef(null)
  const id = useId()

  // Trigger search when debounced value changes (but not on first mount)
  useEffect(() => {
    if (debouncedValue !== prevDebounced.current && debouncedValue.trim()) {
      prevDebounced.current = debouncedValue
      onTextSearch(debouncedValue.trim())
    }
  }, [debouncedValue, onTextSearch])

  // Sync if parent clears
  useEffect(() => {
    if (value === '') setInputValue('')
  }, [value])

  const handleKeyDown = useCallback(
    (e) => {
      if (e.key === 'Enter' && inputValue.trim()) {
        onTextSearch(inputValue.trim())
      }
    },
    [inputValue, onTextSearch]
  )

  const handleFileChange = useCallback(
    (e) => {
      const file = e.target.files?.[0]
      if (!file) return
      const previewUrl = URL.createObjectURL(file)
      onImageSearch(file, previewUrl)
      // Reset input so same file can be re-selected
      e.target.value = ''
    },
    [onImageSearch]
  )

  const handleCameraFileChange = useCallback(
    (e) => {
      const file = e.target.files?.[0]
      if (!file) return
      const previewUrl = URL.createObjectURL(file)
      onImageSearch(file, previewUrl)
      e.target.value = ''
      setShowCameraCapture(false)
    },
    [onImageSearch]
  )

  const handleOpenCamera = useCallback(async () => {
    // Attempt to use getUserMedia; if unsupported, fallback to file capture input
    if (navigator.mediaDevices && navigator.mediaDevices.getUserMedia) {
      try {
        setShowCameraCapture(true)
        const stream = await navigator.mediaDevices.getUserMedia({ video: true })
        if (videoRef.current) videoRef.current.srcObject = stream
      } catch (err) {
        // fallback to input capture on permission error
        cameraInputRef.current?.click()
      }
    } else {
      cameraInputRef.current?.click()
    }
  }, [])

  const handleCapture = useCallback(() => {
    const video = videoRef.current
    const canvas = canvasRef.current
    if (!video || !canvas) return
    canvas.width = video.videoWidth
    canvas.height = video.videoHeight
    const ctx = canvas.getContext('2d')
    ctx.drawImage(video, 0, 0)
    canvas.toBlob((blob) => {
      if (!blob) return
      const file = new File([blob], `capture-${id}.jpg`, { type: 'image/jpeg' })
      const previewUrl = URL.createObjectURL(file)
      onImageSearch(file, previewUrl)
      // stop video tracks
      const tracks = video.srcObject?.getTracks?.() || []
      tracks.forEach((t) => t.stop())
      setShowCameraCapture(false)
    }, 'image/jpeg')
  }, [onImageSearch, id])

  const handleDrop = useCallback(
    (e) => {
      e.preventDefault()
      const file = e.dataTransfer.files?.[0]
      if (file && file.type.startsWith('image/')) {
        const previewUrl = URL.createObjectURL(file)
        onImageSearch(file, previewUrl)
      }
    },
    [onImageSearch]
  )

  const handleClear = useCallback(() => {
    setInputValue('')
    prevDebounced.current = ''
    onClear()
  }, [onClear])

  const hasQuery = inputValue.trim() || imagePreviewUrl

  return (
    <div
      className="flex items-center gap-2 bg-gray-900 border border-gray-700 rounded-xl px-3 py-2 focus-within:border-primary-500 transition-colors"
      onDragOver={(e) => e.preventDefault()}
      onDrop={handleDrop}
    >
      {/* Image preview OR search icon */}
      {imagePreviewUrl ? (
        <img
          src={imagePreviewUrl}
          alt="query"
          className="w-7 h-7 rounded object-cover flex-shrink-0"
        />
      ) : (
        <Search size={16} className="text-gray-500 flex-shrink-0" />
      )}

      {/* Text input */}
      <input
        type="text"
        value={inputValue}
        onChange={(e) => setInputValue(e.target.value)}
        onKeyDown={handleKeyDown}
        placeholder={imagePreviewUrl ? 'Or type a query…' : 'Search images…'}
        className="flex-1 bg-transparent text-sm text-gray-100 placeholder-gray-600 outline-none min-w-0"
        disabled={isLoading}
      />

      {/* Loading spinner */}
      {isLoading && (
        <div className="w-4 h-4 rounded-full border-2 border-primary-500 border-t-transparent animate-spin flex-shrink-0" />
      )}

      {/* Clear */}
      {hasQuery && !isLoading && (
        <button
          onClick={handleClear}
          className="text-gray-600 hover:text-gray-300 transition-colors flex-shrink-0"
          aria-label="Clear search"
        >
          <X size={15} />
        </button>
      )}

      {/* Upload button */}
      <button
        onClick={() => fileInputRef.current?.click()}
        disabled={isLoading}
        className={clsx(
          'flex-shrink-0 p-1.5 rounded-lg transition-colors',
          'text-gray-500 hover:text-primary-400 hover:bg-gray-800',
          'disabled:opacity-40'
        )}
        title="Search by image (or drag & drop)"
        aria-label="Upload image"
      >
        <Upload size={15} />
      </button>

      {/* Camera button */}
      <button
        onClick={handleOpenCamera}
        disabled={isLoading}
        className={clsx(
          'flex-shrink-0 p-1.5 rounded-lg transition-colors',
          'text-gray-500 hover:text-primary-400 hover:bg-gray-800',
          'disabled:opacity-40'
        )}
        title="Capture from camera"
        aria-label="Camera capture"
      >
        <ImageIcon size={15} />
      </button>

      <input
        ref={fileInputRef}
        type="file"
        accept="image/*"
        onChange={handleFileChange}
        className="hidden"
      />

      {/* Hidden file input with capture for mobile fallback */}
      <input
        ref={cameraInputRef}
        type="file"
        accept="image/*"
        capture="environment"
        onChange={handleCameraFileChange}
        className="hidden"
      />

      {/* Camera capture overlay */}
      {showCameraCapture && (
        <div className="fixed inset-0 z-50 flex items-center justify-center bg-black/80">
          <div className="bg-gray-900 rounded-lg p-4">
            <video ref={videoRef} autoPlay playsInline className="w-80 h-56 bg-black" />
            <div className="flex gap-2 mt-2">
              <button onClick={handleCapture} className="btn btn-primary">Capture</button>
              <button
                onClick={() => {
                  // stop tracks
                  const tracks = videoRef.current?.srcObject?.getTracks?.() || []
                  tracks.forEach((t) => t.stop())
                  setShowCameraCapture(false)
                }}
                className="btn"
              >
                Cancel
              </button>
            </div>
            <canvas ref={canvasRef} className="hidden" />
          </div>
        </div>
      )}
    </div>
  )
}
