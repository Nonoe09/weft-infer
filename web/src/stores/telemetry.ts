// The console's single timer. Every view reads these stores; nobody polls the engine on
// its own. One tick refreshes telemetry and the cluster topology, so the mesh page, the
// topbar badge and the KPIs always describe the same instant.
//
// Polling pauses while the tab is hidden, backs off to 5 s after a failure (design
// system section 4, "disconnected") and stops entirely when the server rejects the API
// key: a 401 must open the key prompt, never a request storm at 1 Hz.

import { ApiError, api } from '../api/client'
import { weftConsole } from '../api/hostBridge'
import type { Telemetry } from '../api/types'
import { refreshCluster } from './cluster'
import { createStore } from './createStore'

export interface TelemetryState {
  data: Telemetry | null
  error: string
  connected: boolean
  lastAt: number
}

const FAST_MS = 1000
const SLOW_MS = 5000

export const telemetryStore = createStore<TelemetryState>({
  data: null,
  error: '',
  connected: false,
  lastAt: 0,
})

let timer: number | null = null
let inflight: AbortController | null = null
let started = false
let paused = false
let listening = false

function clearTimer(): void {
  if (timer !== null) window.clearTimeout(timer)
  timer = null
}

function schedule(delay: number): void {
  clearTimer()
  timer = window.setTimeout(() => void tick(), delay)
}

async function tick(): Promise<void> {
  if (!started || paused) return
  // A generic /v1 endpoint has no `/v1/system/telemetry`; polling it would paint a false
  // "offline" badge and burn a 401 storm.
  if (!weftConsole()) return
  if (document.hidden) {
    schedule(FAST_MS)
    return
  }
  inflight?.abort()
  inflight = new AbortController()
  try {
    const data = await api.telemetry(inflight.signal)
    // A proxy or an older engine can answer 200 with a different JSON shape. One malformed
    // sample must never reach the views: an unguarded `data.memory` used to unmount the
    // whole shell as a blank window.
    if (!data || typeof data !== 'object' || !data.memory || !data.state) {
      throw new ApiError(200, 'the endpoint did not return a telemetry payload')
    }
    const wasConnected = telemetryStore.get().connected
    telemetryStore.set(() => ({ data, error: '', connected: true, lastAt: Date.now() }))
    if (!wasConnected) window.dispatchEvent(new Event('weft:engine-reconnected'))
    await refreshCluster()
    schedule(FAST_MS)
  } catch (err) {
    if (err instanceof DOMException && err.name === 'AbortError') return
    const message = err instanceof ApiError ? err.message : 'engine unreachable'
    telemetryStore.set((s) => ({ ...s, error: message, connected: false }))
    // The 401 observer pauses the timer; do not schedule another round in that case.
    if (paused) return
    schedule(SLOW_MS)
  }
}

export function startTelemetry(): void {
  if (!weftConsole()) {
    telemetryStore.set(() => ({ data: null, error: '', connected: false, lastAt: 0 }))
    return
  }
  if (started) return
  started = true
  void tick()
  if (!listening) {
    listening = true
    document.addEventListener('visibilitychange', () => {
      if (!document.hidden && !paused) void tick()
    })
  }
}

/** Drop stale state and immediately poll the (possibly new) active profile again. */
export function restartTelemetry(): void {
  pauseTelemetry()
  inflight?.abort()
  inflight = null
  started = false
  paused = false
  telemetryStore.set(() => ({ data: null, error: '', connected: false, lastAt: 0 }))
  startTelemetry()
}

export function stopTelemetry(): void {
  started = false
  clearTimer()
  inflight?.abort()
  inflight = null
}

/** Suspend the timer (missing/rejected API key). Idempotent. */
export function pauseTelemetry(): void {
  paused = true
  clearTimer()
  inflight?.abort()
  inflight = null
}

/** Resume after a key was accepted, with an immediate sample. */
export function resumeTelemetry(): void {
  paused = false
  if (!started) return
  clearTimer()
  void tick()
}

export function telemetryPaused(): boolean {
  return paused
}

/** Force an immediate poll (used after load/unload so the UI does not lag a second). */
export async function refreshTelemetry(): Promise<void> {
  clearTimer()
  await tick()
}
