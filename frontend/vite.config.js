import { defineConfig } from 'vite'
import react from '@vitejs/plugin-react'

export default defineConfig({
  plugins: [react()],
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
})
