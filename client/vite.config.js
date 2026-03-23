import { defineConfig } from 'vite'
import react from '@vitejs/plugin-react'
import tailwindcss from '@tailwindcss/vite'
import path from 'path'

export default defineConfig({
  plugins: [react(), tailwindcss()],
  resolve: {
    alias: {
      '@': path.resolve(__dirname, './src'),
    },
  },
  server: {
    proxy: {
      '/data': 'http://localhost:5009',
      '/crawl': 'http://localhost:5009',
      '/analysis': 'http://localhost:5009',
      '/download': 'http://localhost:5009',
      '/analyze.html': 'http://localhost:5009',
    },
  },
})
