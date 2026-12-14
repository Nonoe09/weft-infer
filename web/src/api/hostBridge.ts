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
  /** External MCP clients. */
  localMcp: boolean
  /** Attachment sandbox and the media job queue (desktop only). */
  localMedia: boolean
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

interface TauriInternals {
  invoke?: (cmd: string, args?: Record<string, unknown>) => Promise<unknown>
}

declare global {
  interface Window {
    __WEFT_API_BASE__?: string
    __TAURI__?: TauriGlobal
    __TAURI_INTERNALS__?: TauriInternals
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
    localMcp: desktop,
    localMedia: desktop,
  }
}

/**
 * Which product the active profile points at. A `weft` profile gets the full console; an
 * `openai_compat` one only speaks `/v1`, so every Weft-only poll and page must stand down.
 * Kept here (a dependency-free module) so the stores can read it without an import cycle.
 */
export type ProfileKindWire = 'weft' | 'openai_compat'

let activeKind: ProfileKindWire = 'weft'

export function setActiveProfileKind(kind: string): void {
  activeKind = kind === 'openai_compat' ? 'openai_compat' : 'weft'
}

export function activeProfileKind(): ProfileKindWire {
  return activeKind
}

/** True when the active profile is a Weft engine (telemetry, cluster, model manager). */
export function weftConsole(): boolean {
  return activeKind === 'weft'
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
  if (api) return api(cmd, args ?? {}).then((value) => value as T)
  // The IPC bridge exists even when the global API bundle was not injected
  // (`withGlobalTauri` off); its `invoke` takes the same two arguments, so use it instead
  // of rejecting a command the shell can actually run.
  const internals = typeof window === 'undefined' ? undefined : window.__TAURI_INTERNALS__
  const raw = internals?.invoke
  if (internals && typeof raw === 'function') {
    return raw.call(internals, cmd, args ?? {}).then((value) => value as T)
  }
  return Promise.reject(new Error(`native command "${cmd}" needs the desktop shell`))
}

/**
 * Returns an unlisten function; a no-op in the browser. In the desktop shell a missing
 * event bridge is an error, never a silent no-op: without it a turn would run and stream
 * into nothing, leaving the UI stuck on "working…" with no explanation.
 */
export async function listenHost<T>(event: string, handler: (payload: T) => void): Promise<() => void> {
  const api = host()?.event?.listen
  if (!api) {
    if (isDesktopShell()) {
      throw new Error(`the desktop event bridge is unavailable, so "${event}" cannot arrive`)
    }
    return () => undefined
  }
  return api(event, (frame) => handler(frame.payload as T))
}
