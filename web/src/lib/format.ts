// Formatting helpers. Every physical value in the console goes through these so units
// and precision stay consistent, and `.tnum` keeps the columns from jittering.

import { currentLocale } from '../i18n'

export function fmtBytes(bytes: number, digits = 1): string {
  if (!Number.isFinite(bytes) || bytes <= 0) return '0 B'
  const units = ['B', 'KiB', 'MiB', 'GiB', 'TiB']
  let value = bytes
  let unit = 0
  while (value >= 1024 && unit < units.length - 1) {
    value /= 1024
    unit += 1
  }
  return `${value.toFixed(unit === 0 ? 0 : digits)} ${units[unit]}`
}

export function fmtMb(megabytes: number, digits = 0): string {
  if (!Number.isFinite(megabytes) || megabytes <= 0) return '0 MB'
  if (megabytes >= 1024) return `${(megabytes / 1024).toFixed(2)} GiB`
  return `${megabytes.toFixed(digits)} MB`
}

export function fmtInt(value: number): string {
  if (!Number.isFinite(value)) return '0'
  return Math.round(value).toLocaleString('en-US')
}

export function fmtNum(value: number, digits = 1): string {
  if (!Number.isFinite(value)) return '0'
  return value.toFixed(digits)
}

export function fmtMs(ms: number): string {
  if (!Number.isFinite(ms) || ms <= 0) return '—'
  if (ms >= 1000) return `${(ms / 1000).toFixed(2)} s`
  return `${ms.toFixed(1)} ms`
}

export function fmtSpeed(tokPerSec: number): string {
  if (!Number.isFinite(tokPerSec) || tokPerSec <= 0) return '—'
  return `${tokPerSec.toFixed(1)} tok/s`
}

export function fmtPercent(ratio: number, digits = 0): string {
  if (!Number.isFinite(ratio)) return '0%'
  return `${(ratio * 100).toFixed(digits)}%`
}

export function fmtRelative(ts: number): string {
  const delta = Date.now() - ts
  const zh = currentLocale() === 'zh-CN'
  if (delta < 60_000) return zh ? '刚刚' : 'just now'
  if (delta < 3_600_000) return zh ? `${Math.floor(delta / 60_000)} 分钟前` : `${Math.floor(delta / 60_000)}m ago`
  if (delta < 86_400_000) return zh ? `${Math.floor(delta / 3_600_000)} 小时前` : `${Math.floor(delta / 3_600_000)}h ago`
  return zh ? `${Math.floor(delta / 86_400_000)} 天前` : `${Math.floor(delta / 86_400_000)}d ago`
}
