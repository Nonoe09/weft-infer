import { defineConfig } from 'vite'
import react from '@vitejs/plugin-react'
import { viteSingleFile } from 'vite-plugin-singlefile'

// The console ships inside the `weft` binary, so the build must collapse to exactly
// one HTML document with inline CSS/JS and no network request of any kind.
export default defineConfig({
  base: './',
  plugins: [react(), viteSingleFile()],
  build: {
    target: 'es2020',
    cssCodeSplit: false,
    assetsInlineLimit: 100_000_000,
    chunkSizeWarningLimit: 8192,
    reportCompressedSize: false,
  },
})
