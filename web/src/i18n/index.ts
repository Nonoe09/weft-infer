// Typed zero-dependency i18n: English is the literal key, zh.ts maps it to Chinese.
import { useSyncExternalStore } from 'react'

import type { MessageKey } from './keys'
import { zh } from './zh'

export type Locale = 'zh-CN' | 'en-US'
export { type MessageKey }

const STORAGE_KEY = 'weft.locale'
const listeners = new Set<() => void>()

function detect(): Locale {
  const forced = new URLSearchParams(window.location.search).get('locale')
  if (forced === 'zh-CN' || forced === 'en-US') return forced
  const saved = localStorage.getItem(STORAGE_KEY)
  if (saved === 'zh-CN' || saved === 'en-US') return saved
  return /^zh/i.test(navigator.language || '') ? 'zh-CN' : 'en-US'
}

let locale: Locale = detect()

function interpolate(value: string, vars?: Record<string, string | number>): string {
  if (!vars) return value
  return value.replace(/\{(\w+)\}/g, (whole, key: string) =>
    Object.prototype.hasOwnProperty.call(vars, key) ? String(vars[key]) : whole,
  )
}

function hashKey(value: string): string {
  let hash = 2166136261
  for (let i = 0; i < value.length; i += 1) {
    hash ^= value.charCodeAt(i)
    hash = Math.imul(hash, 16777619)
  }
  return ((hash >>> 0) % 1679616).toString(36)
}

export function t(key: MessageKey, vars?: Record<string, string | number>): string {
  const raw = locale === 'zh-CN' ? zh[hashKey(key)] ?? key : key
  return interpolate(raw, vars)
}

/** Maps the server's atomic loading stage to a translatable label key. */
export function loadingStageKey(stage: string): MessageKey {
  switch (stage) {
    case 'unloading':
      return 'Unloading'
    case 'reading_weights':
      return 'Reading weights'
    case 'allocating_vram':
      return 'Allocating VRAM'
    case 'warming_up':
      return 'Warming up'
    case 'ready':
      return 'Ready'
    case 'error':
      return 'failed'
    case 'idle':
      return 'idle'
    default:
      return 'Loading…'
  }
}

export function setLocale(next: Locale): void {
  if (next === locale) return
  locale = next
  localStorage.setItem(STORAGE_KEY, next)
  document.documentElement.lang = next
  document.documentElement.dataset.locale = next
  document.title = next === 'zh-CN' ? 'Weft Loom · 精工织纬' : 'Weft Loom · woven with care'
  listeners.forEach((listener) => listener())
}

export function toggleLocale(): void {
  setLocale(locale === 'zh-CN' ? 'en-US' : 'zh-CN')
}

export function currentLocale(): Locale {
  return locale
}

export function initI18n(): void {
  document.documentElement.lang = locale
  document.documentElement.dataset.locale = locale
  document.title = locale === 'zh-CN' ? 'Weft Loom · 精工织纬' : 'Weft Loom · woven with care'
}

function subscribe(listener: () => void): () => void {
  listeners.add(listener)
  return () => listeners.delete(listener)
}

export function useI18n(): { locale: Locale; t: typeof t; toggle: () => void } {
  const value = useSyncExternalStore(subscribe, currentLocale, currentLocale)
  return { locale: value, t, toggle: toggleLocale }
}
