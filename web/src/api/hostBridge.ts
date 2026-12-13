// Where the console talks to the engine, and what the host can actually do.
//
// Browser mode: the page is served by `weft serve`, so the origin is the API and every
// desktop-only surface stays hidden. Desktop mode: Tauri injects `window.__TAURI__`
// (`withGlobalTauri`), the same bundle runs inside the shell, and the capability bits
// below turn on the profile switcher, workspace binding and the agent panel.
//
// The bridge is deliberately tiny: one invoke wrapper and one event wrapper, no
// @tauri-apps/api dependency, so the single-file build stays far below its budget.

export interface HostCapabilities {
  isDesktop: boolean
  /** SQLite-backed profiles and session storage. */
  nativeProfiles: boolean
  /** Native folder picker and workspace sandbox. */
  localWorkspace: boolean
  /** Audited, permission-gated shell execution. */
  localShell: boolean
  /** External MCP clients arrive in checkpoint 4B. */
  localMcp: boolean
}

interface TauriEvent {
  payload: unknown
}

interface TauriGlobal {
  core?: { invoke?: (cmd: string, args?: Record<string, unknown>) => Promise<unknown> }
  event?: {
    listen?: (event: string, handler: (event: TauriEvent) => void) => Promise<() => void>
  }
}

declare global {
  interface Window {
    __WEFT_API_BASE__?: string
    __TAURI__?: TauriGlobal
    __TAURI_INTERNALS__?: unknown
  }
}

const DEFAULT_SIDECAR_ORIGIN = 'http://127.0.0.1:8080'

function host(): TauriGlobal | null {
  if (typeof window === 'undefined') return null
  const candidate = window.__TAURI__
  if (candidate && typeof candidate === 'object') return candidate
  return null
}

export function isDesktopShell(): boolean {
  return host() !== null || (typeof window !== 'undefined' && Boolean(window.__TAURI_INTERNALS__))
}

export function hostCapabilities(): HostCapabilities {
  const desktop = isDesktopShell()
  return {
    isDesktop: desktop,
    nativeProfiles: desktop,
    localWorkspace: desktop,
    localShell: desktop,
    localMcp: false,
  }
}

/** Absolute origin (no trailing slash) that HTTP requests and SSE streams target. */
let desktopOrigin = ''

export function setDesktopOrigin(origin: string): void {
  desktopOrigin = origin.trim().replace(/\/+$/, '')
}

export function apiBaseUrl(): string {
  if (typeof window === 'undefined') return ''
  if (isDesktopShell() && desktopOrigin.length > 0) return desktopOrigin
  const injected = window.__WEFT_API_BASE__
  if (injected && injected.trim().length > 0) return injected.replace(/\/+$/, '')
  if (isDesktopShell()) return DEFAULT_SIDECAR_ORIGIN
  return window.location.origin
}

export function absoluteUrl(path: string): string {
  return `${apiBaseUrl()}${path.startsWith('/') ? path : `/${path}`}`
}

/** Rejects (never throws) outside the desktop shell, so browser code paths stay calm. */
export function invokeHost<T>(cmd: string, args?: Record<string, unknown>): Promise<T> {
  const api = host()?.core?.invoke
  if (!api) {
    return Promise.reject(new Error(`native command "${cmd}" needs the desktop shell`))
  }
  return api(cmd, args ?? {}).then((value) => value as T)
}

/** Returns an unlisten function; a no-op in the browser. */
export async function listenHost<T>(event: string, handler: (payload: T) => void): Promise<() => void> {
  const api = host()?.event?.listen
  if (!api) return () => undefined
  const unlisten = await api(event, (frame) => handler(frame.payload as T))
  return unlisten
}
