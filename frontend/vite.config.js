import { defineConfig } from 'vite'
import react from '@vitejs/plugin-react'
import tailwindcss from '@tailwindcss/vite'

// The dev server proxies /api to FastAPI, so the frontend never hard-codes a backend URL.
export default defineConfig({
  plugins: [react(), tailwindcss()],
  build: { chunkSizeWarningLimit: 1000 },
  server: {
    port: 5173,
    proxy: { '/api': { target: process.env.VITE_API_URL || 'http://127.0.0.1:8000', changeOrigin: true } },
  },
})
