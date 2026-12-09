import { defineConfig } from 'vite'
import react from '@vitejs/plugin-react'

// In dev (npm run dev) the screen runs on Vite and these calls go to the FastAPI server.
// In production FastAPI serves the built files from dist/, so no proxy is needed.
const api = 'http://127.0.0.1:8000'

export default defineConfig({
  plugins: [react()],
  server: {
    proxy: { '/score': api, '/meta': api, '/health': api },
  },
  build: { outDir: 'dist', emptyOutDir: true },
})
