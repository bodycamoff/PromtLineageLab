import {defineConfig} from 'vite'
export default defineConfig({
  base: '/static/converter/',
  build: { outDir: '../app/static/converter', emptyOutDir: true },
  server: {proxy:{'/api':'http://127.0.0.1:8000'}}
})
