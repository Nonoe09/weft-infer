// The console's single telemetry timer. Every view reads this store; nobody polls the
// engine on its own. Polling pauses while the tab is hidden and backs off to 5 s after a
// failure (design system section 4, "disconnected").

import { ApiError, api } from '../api/client'
import type { Telemetry } from '../api/types'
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

function schedule(delay: number): void {
  if (timer !== null) window.clearTimeout(timer)
  timer = window.setTimeout(() => void tick(), delay)
}

async function tick(): Promise<void> {
  if (!started) return
  if (document.hidden) {
    schedule(FAST_MS)
    return
  }
  inflight?.abort()
  inflight = new AbortController()
  try {
    const data = await api.telemetry(inflight.signal)
    telemetryStore.set(() => ({ data, error: '', connected: true, lastAt: Date.now() }))
    schedule(FAST_MS)
  } catch (err) {
    if (err instanceof DOMException && err.name === 'AbortError') return
    const message = err instanceof ApiError ? err.message : 'engine unreachable'
    telemetryStore.set((s) => ({ ...s, error: message, connected: false }))
    schedule(SLOW_MS)
  }
}

export function startTelemetry(): void {
  if (started) return
  started = true
  void tick()
  document.addEventListener('visibilitychange', () => {
    if (!document.hidden) void tick()
  })
}

export function stopTelemetry(): void {
  started = false
  if (timer !== null) window.clearTimeout(timer)
  timer = null
  inflight?.abort()
  inflight = null
}

/** Force an immediate poll (used after load/unload so the UI does not lag a second). */
export async function refreshTelemetry(): Promise<void> {
  if (timer !== null) window.clearTimeout(timer)
  timer = null
  await tick()
}
