// API-key lifecycle for the console.
//
// Boot order matters: `/health` is public and says whether `/v1/*` is protected, so the
// app must ask before it starts the 1 s poll. A missing key (or a 401 anywhere) pauses
// the timer and raises this prompt; a key is only stored after a real
// `GET /v1/system/telemetry` with it returns 200.

import { hasApiKey, readApiKey, writeApiKey } from '../api/auth'
import { api, setUnauthorizedHandler } from '../api/client'
import { isDesktopShell } from '../api/hostBridge'
import { refreshAll } from './catalog'
import { createStore } from './createStore'
import { pauseTelemetry, resumeTelemetry } from './telemetry'
import { ui } from './ui'

export interface AuthState {
  /** `/health` says the server enforces a key on `/v1/*`. */
  required: boolean
  hasKey: boolean
  open: boolean
  checking: boolean
  /** Set when the last protected request came back 401. */
  rejected: boolean
  error: string
}

export const authStore = createStore<AuthState>({
  required: false,
  hasKey: hasApiKey(),
  open: false,
  checking: false,
  rejected: false,
  error: '',
})

/** The single 401 observer: stop the timer before the next poll can fire. */
setUnauthorizedHandler(() => {
  pauseTelemetry()
  if (isDesktopShell()) {
    // The desktop shell never shows the browser key prompt. The active profile's key is
    // managed in SQLite; point the user at the profile manager instead.
    authStore.set((s) => ({
      ...s,
      required: true,
      rejected: true,
      open: false,
      error: 'The active profile was rejected (401). Check its API key in Profiles.',
    }))
    window.dispatchEvent(new CustomEvent('weft:open-profiles', { detail: { reason: 'auth' } }))
    return
  }
  authStore.set((s) => ({
    ...s,
    required: true,
    rejected: true,
    open: true,
    error: s.error.length > 0 ? s.error : 'The server rejected the stored key (401).',
  }))
})

export function currentKey(): string {
  return readApiKey()
}

export function openAuth(): void {
  authStore.set((s) => ({ ...s, open: true, error: '' }))
}

export function closeAuth(): void {
  authStore.set((s) => ({ ...s, open: false }))
}

/**
 * Reads `/health` and decides whether polling may start. Returns false when the console
 * must wait for a key before touching `/v1/*`.
 */
export async function bootstrapAuth(): Promise<boolean> {
  if (isDesktopShell()) {
    // Legacy desktop builds wrote the key into localStorage. The Rust proxy owns the
    // credential now, so remove that copy instead of leaving a second plaintext key.
    if (hasApiKey()) {
      writeApiKey('')
      authStore.set((s) => ({ ...s, hasKey: false }))
    }
    // The Rust proxy already carries the profile credential; there is nothing to prompt
    // for. A missing profile surfaces through the profile manager instead.
    try {
      const health = await api.health()
      authStore.set((s) => ({ ...s, required: health.auth_required, rejected: false, open: false }))
    } catch {
      // Telemetry will show the connection error.
    }
    return true
  }
  try {
    const health = await api.health()
    // `/health` is authoritative, but a 401 already observed in this session still
    // means a key is needed even if the probe raced a restart.
    authStore.set((s) => ({ ...s, required: health.auth_required || s.rejected }))
  } catch {
    // Engine unreachable: telemetry reports the disconnect, auth is unknown for now.
  }
  const state = authStore.get()
  if (state.required && !state.hasKey) {
    pauseTelemetry()
    authStore.set((s) => ({ ...s, open: true }))
    return false
  }
  return true
}

/** Validate first, persist second: a rejected key never reaches localStorage. */
export async function saveKey(candidate: string): Promise<boolean> {
  const key = candidate.trim()
  if (key.length === 0) {
    authStore.set((s) => ({ ...s, error: 'Enter the key printed by weft serve --api-key.' }))
    return false
  }
  authStore.set((s) => ({ ...s, checking: true, error: '' }))
  const result = await api.verifyKey(key)
  if (!result.ok) {
    const message =
      result.status === 401
        ? 'That key was rejected (401 Unauthorized).'
        : result.status === 0
          ? 'Engine unreachable — is weft serve running?'
          : `Verification failed (HTTP ${result.status}).`
    authStore.set((s) => ({ ...s, checking: false, error: message }))
    return false
  }
  writeApiKey(key)
  authStore.set((s) => ({
    ...s,
    hasKey: true,
    open: false,
    checking: false,
    rejected: false,
    error: '',
  }))
  resumeTelemetry()
  await refreshAll()
  ui.toast('API key verified', 'success')
  return true
}

export function clearKey(): void {
  writeApiKey('')
  authStore.set((s) => ({ ...s, hasKey: false, rejected: false, error: '' }))
  pauseTelemetry()
  if (authStore.get().required) authStore.set((s) => ({ ...s, open: true }))
}
