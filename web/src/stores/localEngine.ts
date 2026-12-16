// Bundled local engine state shared by the Models page, profile switcher and engine
// pulse: start/stop commands, live startup log polling and one guarded auto-start.
import { desktop, type SidecarStatus } from '../api/desktop'
import { hostCapabilities, weftConsole } from '../api/hostBridge'
import { refreshAll } from './catalog'
import { createStore } from './createStore'
import { refreshTelemetry, startTelemetry } from './telemetry'

export interface LocalEngineState {
  status: SidecarStatus | null
  phase: 'idle' | 'starting' | 'error'
  error: string
}

export const localEngineStore = createStore<LocalEngineState>({ status: null, phase: 'idle', error: '' })

const caps = hostCapabilities()
let pollTimer: number | null = null
let starting = false

function describe(error: unknown): string {
  return error instanceof Error ? error.message : String(error)
}

export function isLocalProfile(
  profile: { name?: string; base_url: string; kind?: string } | null | undefined,
): boolean {
  if (!profile) return false
  if (profile.kind && profile.kind !== 'weft') return false
  try {
    const host = new URL(profile.base_url).hostname
    return host === '127.0.0.1' || host === 'localhost' || host === '::1' || host === '[::1]'
  } catch {
    return false
  }
}

function stopPolling(): void {
  if (pollTimer !== null) {
    window.clearInterval(pollTimer)
    pollTimer = null
  }
}

export async function refreshLocalEngine(): Promise<SidecarStatus | null> {
  if (!caps.isDesktop) return null
  try {
    const status = await desktop.localEngine.status()
    localEngineStore.set((state) => ({ ...state, status }))
    return status
  } catch {
    return null
  }
}

export async function startLocalEngine(): Promise<boolean> {
  if (!caps.isDesktop || starting) return false
  starting = true
  stopPolling()
  localEngineStore.set((state) => ({ ...state, phase: 'starting', error: '' }))
  pollTimer = window.setInterval(() => {
    void refreshLocalEngine()
  }, 500)
  try {
    const status = await desktop.localEngine.start()
    stopPolling()
    localEngineStore.set(() => ({ status, phase: 'idle', error: '' }))
    window.dispatchEvent(new Event('weft:engine-reconnected'))
    if (weftConsole()) {
      startTelemetry()
      await refreshAll()
      await refreshTelemetry()
    }
    return true
  } catch (error) {
    stopPolling()
    const message = describe(error)
    const status = await refreshLocalEngine()
    localEngineStore.set(() => ({ status, phase: 'error', error: message }))
    return false
  } finally {
    starting = false
  }
}

export async function stopLocalEngine(): Promise<void> {
  if (!caps.isDesktop) return
  stopPolling()
  try {
    const status = await desktop.localEngine.stop()
    localEngineStore.set(() => ({ status, phase: 'idle', error: '' }))
  } catch (error) {
    localEngineStore.set((state) => ({ ...state, phase: 'error', error: describe(error) }))
  }
}

/** Auto-start the bundled engine once after booting/switching to an offline local profile. */
export async function maybeAutoStartLocalEngine(
  profile: { name?: string; base_url: string; kind?: string } | null,
  offline: boolean,
): Promise<void> {
  if (!offline || !caps.isDesktop || starting || !isLocalProfile(profile)) return
  const status = await refreshLocalEngine()
  if (!status || !status.sidecar_available || status.running || status.starting) return
  void startLocalEngine()
}
