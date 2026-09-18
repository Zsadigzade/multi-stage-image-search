// transformers.js reports every file it loads: 'initiate', then 'download' only when the
// file is fetched over the network, 'progress' with bytes, and 'done'. A first visit to
// the static demo downloads 127 MB before the first search can answer, and without this
// the page showed skeleton cards for a minute with no reason given. Files served from the
// browser's cache never send 'download', so a returning visitor sees nothing.

const LABELS = {
  'Xenova/clip-vit-base-patch32': 'text retrieval model',
  'Xenova/dinov2-base': 'image retrieval model',
}

export function modelLabel(repo) {
  return LABELS[repo] ?? repo
}

export function megabytes(bytes) {
  return `${Math.round(bytes / 1e6)} MB`
}

export function createModelStatus() {
  const models = new Map()
  const listeners = new Set()
  let cached = []

  function rebuild() {
    cached = []
    for (const [model, files] of models) {
      const active = [...files.values()].filter((f) => !f.done)
      if (active.length === 0) continue
      cached.push({
        model,
        label: modelLabel(model),
        loaded: [...files.values()].reduce((sum, f) => sum + f.loaded, 0),
        total: [...files.values()].reduce((sum, f) => sum + f.total, 0),
      })
    }
    for (const listener of listeners) listener()
  }

  function report({ status, name, file, loaded, total }) {
    const files = models.get(name)
    if (status === 'download') {
      const entry = files ?? new Map()
      entry.set(file, { loaded: 0, total: 0, done: false })
      models.set(name, entry)
      rebuild()
      return
    }
    const tracked = files?.get(file)
    if (!tracked) return
    if (status === 'progress') {
      tracked.loaded = loaded ?? tracked.loaded
      tracked.total = total ?? tracked.total
      rebuild()
    } else if (status === 'done') {
      tracked.done = true
      tracked.loaded = tracked.total
      if ([...files.values()].every((f) => f.done)) models.delete(name)
      rebuild()
    }
  }

  return {
    report,
    snapshot: () => cached,
    subscribe(listener) {
      listeners.add(listener)
      return () => listeners.delete(listener)
    },
  }
}
