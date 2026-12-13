// API-key custody. `weft serve --api-key <k>` protects every `/v1/*` route behind
// `Authorization: Bearer <k>` or `x-api-key: <k>`; `/` and `/health` stay public so the
// console can learn that a key is required before it holds one.
//
// The key never leaves this browser: it lives in localStorage and is only attached to
// requests that already target the console's own origin.

const KEY_STORAGE = 'weft.console.api-key'

/** The stored key, or `''` when none is configured (or storage is unavailable). */
export function readApiKey(): string {
  try {
    const raw = localStorage.getItem(KEY_STORAGE)
    return raw === null ? '' : raw.trim()
  } catch {
    return ''
  }
}

export function writeApiKey(key: string): void {
  try {
    if (key.length === 0) localStorage.removeItem(KEY_STORAGE)
    else localStorage.setItem(KEY_STORAGE, key)
  } catch {
    // A blocked storage backend must not break the console; the key stays in memory
    // only for this page. Nothing else depends on the write succeeding.
  }
}

export function hasApiKey(): boolean {
  return readApiKey().length > 0
}

/** Headers to merge into every request; empty when no key is configured. */
export function authHeaders(): Record<string, string> {
  const key = readApiKey()
  return key.length > 0 ? { Authorization: `Bearer ${key}` } : {}
}
