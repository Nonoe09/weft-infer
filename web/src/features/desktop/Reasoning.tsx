// Streaming reasoning card: breathing indigo dot + live timer + compact auto-following
// preview while thinking, then a smooth collapse to a one-line summary on completion.

import { useEffect, useLayoutEffect, useRef, useState } from 'react'

import { useI18n } from '../../i18n'

const STORE = 'weft.think.'

function hashText(text: string): string {
  let hash = 2166136261
  for (let i = 0; i < text.length; i += 1) {
    hash ^= text.charCodeAt(i)
    hash = Math.imul(hash, 16777619)
  }
  return (hash >>> 0).toString(36)
}

function storageKey(turnId: string | undefined, text: string): string {
  return turnId && turnId.length > 0 ? `t:${turnId}` : `h:${hashText(text)}:${text.length}`
}

function readDuration(key: string): number {
  try {
    const raw = localStorage.getItem(STORE + key)
    const value = raw ? Number(raw) : 0
    return Number.isFinite(value) && value > 0 ? value : 0
  } catch {
    return 0
  }
}

function saveDuration(key: string, ms: number): void {
  if (!key || ms <= 0) return
  try {
    localStorage.setItem(STORE + key, String(Math.round(ms)))
    if (localStorage.length > 64) {
      const keys: string[] = []
      for (let i = 0; i < localStorage.length; i += 1) {
        const name = localStorage.key(i)
        if (name?.startsWith(STORE)) keys.push(name)
      }
      keys.sort().slice(0, keys.length - 48).forEach((name) => localStorage.removeItem(name))
    }
  } catch {
    // Storage can be unavailable in privacy modes; the timer still works in memory.
  }
}

function secondsLabel(ms: number): string {
  return Math.max(0, ms / 1000).toFixed(1)
}

export function Reasoning({
  text,
  live,
  turnId,
}: {
  text: string
  live: boolean
  turnId?: string
}) {
  const { t } = useI18n()
  const key = storageKey(turnId, text)
  const keyRef = useRef(key)
  const textRef = useRef(text)
  keyRef.current = key
  textRef.current = text
  const startRef = useRef(live ? Date.now() : 0)
  const elapsedRef = useRef(0)
  const previewRef = useRef<HTMLPreElement>(null)
  const [open, setOpen] = useState(live)
  const [elapsed, setElapsed] = useState(0)
  const [duration, setDuration] = useState<number>(() => (live ? 0 : readDuration(key)))

  useLayoutEffect(() => {
    if (!live) {
      setOpen(false)
      const stored = readDuration(keyRef.current) || elapsedRef.current
      if (stored > 0) setDuration(stored)
      return
    }
    startRef.current = Date.now()
    elapsedRef.current = 0
    setElapsed(0)
    setDuration(0)
    setOpen(true)
    const timer = window.setInterval(() => {
      const ms = Date.now() - startRef.current
      elapsedRef.current = ms
      setElapsed(ms)
    }, 100)
    return () => {
      window.clearInterval(timer)
      const ms = Math.max(elapsedRef.current, Date.now() - startRef.current)
      if (ms > 0) {
        elapsedRef.current = ms
        saveDuration(keyRef.current, ms)
      }
    }
  }, [live])

  useEffect(() => {
    if (!live || !open) return
    const node = previewRef.current
    if (node) node.scrollTop = node.scrollHeight
  }, [text, live, open])

  const count = Array.from(text.trim()).length
  const effectiveDuration = live ? elapsed : duration || elapsedRef.current
  const seconds = secondsLabel(effectiveDuration)
  const summary = live
    ? t('Thinking for {s}s', { s: seconds })
    : effectiveDuration > 0
      ? t('Thought for {s}s · {n} chars', { s: seconds, n: count })
      : t('Thought · {n} chars', { n: count })

  return (
    <div className="reasoning-block" data-live={live} data-open={open}>
      <button
        type="button"
        className="reasoning-head"
        onClick={() => setOpen((value) => !value)}
        aria-expanded={open}
      >
        {live ? <span className="reasoning-dot pulse-dot" aria-hidden="true" /> : null}
        <span className="reasoning-summary">{summary}</span>
        <span className="reasoning-caret" aria-hidden="true">
          {open ? '▾' : '▸'}
        </span>
      </button>
      <div className="reasoning-collapse" data-open={open} aria-hidden={!open}>
        <div className="reasoning-collapse-inner">
          <pre ref={previewRef} className="reasoning-pre">
            {text}
          </pre>
        </div>
      </div>
    </div>
  )
}
