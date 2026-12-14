// Zero-dependency, typed i18n with an in-place DOM bridge for the older views.
// New surfaces call `t('key')`; legacy labels are translated on the fly from the same
// dictionary so no screen keeps a stray English MVP label.
import { useSyncExternalStore } from 'react'

import { en, type MessageKey } from './en'
import { zh, zhLiterals } from './zh'

export type Locale = 'zh-CN' | 'en-US'
export { type MessageKey }

const STORAGE_KEY = 'weft.locale'
const listeners = new Set<() => void>()
const literalZh = new Map<string, string>(Object.entries(zhLiterals))
const literalEn = new Map<string, string>()
for (const [english, chinese] of Object.entries(zhLiterals)) {
  if (chinese && !literalEn.has(chinese)) literalEn.set(chinese, english)
}

function detect(): Locale {
  const forced = new URLSearchParams(window.location.search).get('locale')
  if (forced === 'zh-CN' || forced === 'en-US') return forced
  const saved = localStorage.getItem(STORAGE_KEY)
  if (saved === 'zh-CN' || saved === 'en-US') return saved
  return /^zh/i.test(navigator.language || '') ? 'zh-CN' : 'en-US'
}

let locale: Locale = detect()
let listening = false
let observer: MutationObserver | null = null
let scheduled = false

const COUNT_RULES: Array<{ match: RegExp; zh: (m: RegExpMatchArray) => string }> = [
  { match: /^(\d+) msg$/, zh: (m) => `${m[1]} 条消息` },
  { match: /^(\d+) entries$/, zh: (m) => `${m[1]} 个条目` },
  { match: /^(\d+) tools$/, zh: (m) => `${m[1]} 个工具` },
  { match: /^(\d+) image limit$/, zh: (m) => `最多 ${m[1]} 张图片` },
  { match: /^up to (\d+) images per message$/, zh: (m) => `每条消息最多 ${m[1]} 张图片` },
  { match: /^(\d+)K ctx$/, zh: (m) => `${m[1]}K 上下文` },
  { match: /^restored (\d+)$/, zh: (m) => `恢复 ${m[1]} 个` },
  { match: /^deleted (\d+)$/, zh: (m) => `删除 ${m[1]} 个` },
  { match: /^failed (\d+)$/, zh: (m) => `失败 ${m[1]} 个` },
  { match: /^forced (\d+)$/, zh: (m) => `强制 ${m[1]} 个` },
  { match: /^updated (.+)$/, zh: (m) => `更新于 ${m[1]}` },
  { match: /^(\d+) items?$/, zh: (m) => `${m[1]} 项` },
  { match: /^(\d+) too big$/, zh: (m) => `${m[1]} 个过大` },
  { match: /^(\d+) \/ (\d+) samples$/, zh: (m) => `${m[1]} / ${m[2]} 个样本` },
  { match: /^([\d,]+) \/ ([\d,]+) blocks free$/, zh: (m) => `${m[1]} / ${m[2]} 块空闲` },
  { match: /^(\d+) hits · ([\d,]+) reused$/, zh: (m) => `${m[1]} 次命中 · ${m[2]} 复用` },
  { match: /^(\d+) blocks · (\d+) evictions$/, zh: (m) => `${m[1]} 块 · ${m[2]} 次驱逐` },
  { match: /^tiering off · sparse off · swaps (\d+)\/(\d+)$/, zh: (m) => `分层关闭 · 稀疏关闭 · 换出 ${m[1]}/${m[2]}` },
  { match: /^(\d+) steps · spec accept (\d+)%$/, zh: (m) => `${m[1]} 步 · 投机接受 ${m[2]}%` },
  { match: /^([\d,.]+ GiB) arena$/, zh: (m) => `${m[1]} 显存池` },
  { match: /^nvme hot KV (on|off)$/, zh: (m) => `NVMe 热 KV${m[1] === 'on' ? '开启' : '关闭'}` },
]

function interpolate(value: string, vars?: Record<string, string | number>): string {
  if (!vars) return value
  return value.replace(/\{(\w+)\}/g, (whole, key: string) =>
    Object.prototype.hasOwnProperty.call(vars, key) ? String(vars[key]) : whole,
  )
}

export function t(key: MessageKey, vars?: Record<string, string | number>): string {
  const table: Record<string, string> = locale === 'zh-CN' ? zh : en
  return interpolate(table[key] ?? en[key] ?? key, vars)
}

export function translate(value: string, target: Locale = locale): string {
  const text = value.trim()
  if (!text) return value
  const lead = value.slice(0, value.indexOf(text))
  const tail = value.slice(value.indexOf(text) + text.length)
  let out = text
  if (target === 'zh-CN') {
    out = literalZh.get(text) ?? text
    if (out === text) {
      for (const rule of COUNT_RULES) {
        const match = text.match(rule.match)
        if (match) {
          out = rule.zh(match)
          break
        }
      }
    }
  } else {
    out = literalEn.get(text) ?? text
    if (out === text && /[\u4e00-\u9fff]/.test(text)) out = text
  }
  return `${lead}${out}${tail}`
}

function skip(node: Node): boolean {
  const parent = node.parentElement
  if (!parent) return true
  return Boolean(
    parent.closest(
      'script,style,code,pre,textarea,.md,.tnum,[data-no-i18n],.loom-session-title,[contenteditable="true"]',
    ),
  )
}

function walk(root: Node): void {
  if (root.nodeType === Node.TEXT_NODE) {
    if (!skip(root)) {
      const next = translate(root.nodeValue ?? '')
      if (next !== root.nodeValue) root.nodeValue = next
    }
    return
  }
  if (!(root instanceof Element)) return
  for (const attr of ['placeholder', 'title']) {
    const value = root.getAttribute(attr)
    if (value && !root.closest('[data-no-i18n]')) {
      const next = translate(value)
      if (next !== value) root.setAttribute(attr, next)
    }
  }
  root.childNodes.forEach(walk)
}

function apply(): void {
  if (!document.body) return
  observer?.disconnect()
  walk(document.body)
  observer?.observe(document.body, {
    subtree: true,
    childList: true,
    characterData: true,
    attributes: true,
    attributeFilter: ['placeholder', 'title'],
  })
}

function schedule(): void {
  if (scheduled) return
  scheduled = true
  window.requestAnimationFrame(() => {
    scheduled = false
    apply()
  })
}

export function setLocale(next: Locale): void {
  if (next === locale) return
  locale = next
  localStorage.setItem(STORAGE_KEY, next)
  document.documentElement.lang = next
  document.documentElement.dataset.locale = next
  document.title = next === 'zh-CN' ? 'Weft Loom · 精工织纬' : 'Weft Loom · woven with care'
  schedule()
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
  if (listening) return
  listening = true
  observer = new MutationObserver(schedule)
  if (document.body) apply()
  else window.addEventListener('DOMContentLoaded', apply, { once: true })
}

function subscribe(listener: () => void): () => void {
  listeners.add(listener)
  return () => listeners.delete(listener)
}

export function useI18n(): { locale: Locale; t: typeof t; toggle: () => void } {
  const value = useSyncExternalStore(subscribe, currentLocale, currentLocale)
  return { locale: value, t, toggle: toggleLocale }
}
