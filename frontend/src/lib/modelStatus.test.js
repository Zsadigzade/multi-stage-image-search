import { describe, expect, it, vi } from 'vitest'
import { createModelStatus } from './modelStatus'

const TEXT = 'Xenova/clip-vit-base-patch32'
const IMAGE = 'Xenova/dinov2-base'

const event = (status, file, extra = {}) => ({ status, name: TEXT, file, ...extra })

describe('model download status', () => {
  it('reports nothing for files served from the cache', () => {
    const store = createModelStatus()

    store.report(event('initiate', 'onnx/text_model_fp16.onnx'))
    store.report(event('progress', 'onnx/text_model_fp16.onnx', { progress: 100, loaded: 127e6, total: 127e6 }))
    store.report(event('done', 'onnx/text_model_fp16.onnx'))

    expect(store.snapshot()).toEqual([])
  })

  it('reports a network download by model, summing its files', () => {
    const store = createModelStatus()

    store.report(event('download', 'tokenizer.json'))
    store.report(event('progress', 'tokenizer.json', { loaded: 1e6, total: 2e6 }))
    store.report(event('download', 'onnx/text_model_fp16.onnx'))
    store.report(event('progress', 'onnx/text_model_fp16.onnx', { loaded: 49e6, total: 126e6 }))

    expect(store.snapshot()).toEqual([
      { model: TEXT, label: 'text retrieval model', loaded: 50e6, total: 128e6 },
    ])
  })

  it('drops a model once every file it downloaded is done', () => {
    const store = createModelStatus()

    store.report(event('download', 'onnx/text_model_fp16.onnx'))
    store.report(event('progress', 'onnx/text_model_fp16.onnx', { loaded: 5e6, total: 126e6 }))
    store.report(event('done', 'onnx/text_model_fp16.onnx'))

    expect(store.snapshot()).toEqual([])
  })

  it('keeps two models apart and names the image model', () => {
    const store = createModelStatus()

    store.report(event('download', 'onnx/text_model_fp16.onnx'))
    store.report({ status: 'download', name: IMAGE, file: 'onnx/model_fp16.onnx' })
    store.report({ status: 'progress', name: IMAGE, file: 'onnx/model_fp16.onnx', loaded: 1, total: 173e6 })

    expect(store.snapshot().map((s) => s.label)).toEqual(['text retrieval model', 'image retrieval model'])
  })

  it('tells subscribers when the status changes, until they unsubscribe', () => {
    const store = createModelStatus()
    const listener = vi.fn()
    const unsubscribe = store.subscribe(listener)

    store.report(event('download', 'onnx/text_model_fp16.onnx'))
    unsubscribe()
    store.report(event('done', 'onnx/text_model_fp16.onnx'))

    expect(listener).toHaveBeenCalledTimes(1)
  })

  it('returns the same snapshot object while nothing changes, as useSyncExternalStore needs', () => {
    const store = createModelStatus()
    store.report(event('download', 'onnx/text_model_fp16.onnx'))

    expect(store.snapshot()).toBe(store.snapshot())
  })
})
