import path from 'node:path'
import { defineConfig } from 'vite'
import react from '@vitejs/plugin-react'

// `vite build --mode pages` builds the static demo: the same UI, with services/api
// swapped for a version that searches in the browser. Every other build talks to
// the FastAPI backend and never imports the browser engine.
function browserBackend() {
  const replacement = path.resolve(__dirname, 'src/services/pagesApi.js')
  return {
    name: 'browser-backend',
    enforce: 'pre',
    async resolveId(source, importer) {
      if (!importer || !/(^|\/)services\/api(\.js)?$/.test(source)) return null
      return replacement
    },
  }
}

export default defineConfig(({ mode }) => ({
  plugins: [react(), ...(mode === 'pages' ? [browserBackend()] : [])],
  // Not /multi-stage-image-search/: that name is the public source mirror on GitHub.
  base: mode === 'pages' ? process.env.PAGES_BASE ?? '/image-search-demo/' : '/',
  build: mode === 'pages' ? { outDir: 'dist-pages' } : {},
  test: {
    environment: 'jsdom',
    setupFiles: ['./vitest.setup.js'],
    // The suite covers src/ only. Without this, vitest walks node_modules and
    // tries to run other packages' test files.
    include: ['src/**/*.test.{js,jsx}'],
    globals: true,
  },
  server: {
    port: 5173,
    proxy: {
      // Proxy all /api and /media requests to the FastAPI backend
      '/api': {
        target: 'http://localhost:8000',
        changeOrigin: true,
      },
      '/media': {
        target: 'http://localhost:8000',
        changeOrigin: true,
      },
    },
  },
}))
