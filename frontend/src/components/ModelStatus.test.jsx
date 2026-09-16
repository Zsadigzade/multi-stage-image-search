import { act, render, screen } from '@testing-library/react'
import { describe, expect, it } from 'vitest'
import { createModelStatus } from '../lib/modelStatus'
import ModelStatus from './ModelStatus'

function renderWith(store) {
  return render(<ModelStatus subscribe={store.subscribe} getSnapshot={store.snapshot} />)
}

describe('ModelStatus', () => {
  it('renders nothing when no model is downloading', () => {
    const { container } = renderWith(createModelStatus())

    expect(container).toBeEmptyDOMElement()
  })

  it('says which model is downloading, how far along, and that it happens once', () => {
    const store = createModelStatus()
    renderWith(store)

    act(() => {
      store.report({ status: 'download', name: 'Xenova/clip-vit-base-patch32', file: 'm.onnx' })
      store.report({
        status: 'progress',
        name: 'Xenova/clip-vit-base-patch32',
        file: 'm.onnx',
        loaded: 63.5e6,
        total: 127e6,
      })
    })

    const status = screen.getByRole('status')
    expect(status).toHaveTextContent('text retrieval model')
    expect(status).toHaveTextContent('50%')
    expect(status).toHaveTextContent('127 MB')
    expect(status).toHaveTextContent(/once/)
  })

  it('does not print a percentage before the size is known', () => {
    const store = createModelStatus()
    renderWith(store)

    act(() => {
      store.report({ status: 'download', name: 'Xenova/dinov2-base', file: 'm.onnx' })
    })

    expect(screen.getByRole('status')).toHaveTextContent('image retrieval model')
    expect(screen.getByRole('status')).not.toHaveTextContent('%')
  })

  // Seen in Chrome: a model's small config file downloads first, and the line read
  // "100% of 0 MB" for a moment before the 173 MB weights started.
  it('does not quote numbers for a download too small to be the model', () => {
    const store = createModelStatus()
    renderWith(store)

    act(() => {
      store.report({ status: 'download', name: 'Xenova/dinov2-base', file: 'config.json' })
      store.report({ status: 'progress', name: 'Xenova/dinov2-base', file: 'config.json', loaded: 600, total: 600 })
    })

    expect(screen.getByRole('status')).toHaveTextContent('image retrieval model')
    expect(screen.getByRole('status')).not.toHaveTextContent('MB')
  })

  // Seen in Chrome: as a strip under the header it sat behind the preview modal's z-50
  // backdrop, which is exactly where the 173 MB image model is first loaded, behind a
  // spinner that gave no reason for the wait.
  it('floats above the preview modal', () => {
    const store = createModelStatus()
    renderWith(store)

    act(() => {
      store.report({ status: 'download', name: 'Xenova/dinov2-base', file: 'm.onnx' })
    })

    expect(screen.getByRole('status')).toHaveClass('fixed', 'z-[60]')
  })

  it('disappears when the download finishes', () => {
    const store = createModelStatus()
    const { container } = renderWith(store)

    act(() => {
      store.report({ status: 'download', name: 'Xenova/dinov2-base', file: 'm.onnx' })
    })
    act(() => {
      store.report({ status: 'done', name: 'Xenova/dinov2-base', file: 'm.onnx' })
    })

    expect(container).toBeEmptyDOMElement()
  })
})
