// Where the console talks to the engine.
//
// In a browser the console is served by `weft serve` itself, so the origin is the API.
// A future Tauri v2 desktop shell injects `window.__WEFT_API_BASE__` (or runs the
// engine as a sidecar on loopback); nothing else in the app needs to know.

declare global {
  interface Window {
    __WEFT_API_BASE__?: string
    __TAURI_INTERNALS__?: unknown
  }
}

const DEFAULT_SIDECAR_ORIGIN = 'http://127.0.0.1:8080'

export function isDesktopShell(): boolean {
  return typeof window !== 'undefined' && Boolean(window.__TAURI_INTERNALS__)
}

/** Absolute origin (no trailing slash) that every request and SSE stream targets. */
export function apiBaseUrl(): string {
  if (typeof window === 'undefined') return ''
  const injected = window.__WEFT_API_BASE__
  if (injected && injected.trim().length > 0) return injected.replace(/\/+$/, '')
  if (isDesktopShell()) return DEFAULT_SIDECAR_ORIGIN
  return window.location.origin
}

export function absoluteUrl(path: string): string {
  return `${apiBaseUrl()}${path.startsWith('/') ? path : `/${path}`}`
}
