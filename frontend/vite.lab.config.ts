import { defineConfig } from 'vite'

// Build alongside the existing FastAPI static assets. Only this entry owns index.html.
export default defineConfig({
  root: 'lab',
  base: '/static/',
  build: { outDir: '../../app/static', assetsDir: 'experiments', emptyOutDir: false },
})
