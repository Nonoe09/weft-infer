// Data-URL resolution for attachments and generated artefacts.
//
// Bytes only ever arrive as a data URL from the Rust side (which validates the path), so
// the webview never needs a filesystem API and an <img>/<video> can just point at the
// result. Results are cached: a thumbnail strip re-renders on every keystroke.

import { useEffect, useState } from 'react'

import { desktop } from '../../api/desktop'

const cache = new Map<string, string>()
const inflight = new Map<string, Promise<string>>()
const streamCache = new Map<string, string>()

function key(path: string, root: string): string {
  return `${root}|${path}`
}

export async function resolveMedia(path: string, root: string): Promise<string> {
  if (!path) return ''
  const id = key(path, root)
  const hit = cache.get(id)
  if (hit) return hit
  const pending = inflight.get(id)
  if (pending) return pending
  const load = desktop.attachments
    .dataUrl(path, root || undefined)
    .then((url) => {
      cache.set(id, url)
      inflight.delete(id)
      return url
    })
    .catch(() => {
      inflight.delete(id)
      return ''
    })
  inflight.set(id, load)
  return load
}

/** `''` while loading, the data URL once resolved, `''` again on failure. */
export function useMediaUrl(path: string, root: string): string {
  const [url, setUrl] = useState(() => cache.get(key(path, root)) ?? '')
  useEffect(() => {
    if (!path) {
      setUrl('')
      return
    }
    let live = true
    const cached = cache.get(key(path, root))
    if (cached) {
      setUrl(cached)
      return
    }
    void resolveMedia(path, root).then((resolved) => {
      if (live) setUrl(resolved)
    })
    return () => {
      live = false
    }
  }, [path, root])
  return url
}

/** Loopback Range-URL for a video; cached per path so re-renders do not re-fetch IPC. */
export function useStreamUrl(path: string, root: string): string {
  const [url, setUrl] = useState(() => streamCache.get(key(path, root)) ?? '')
  useEffect(() => {
    if (!path) {
      setUrl('')
      return
    }
    const id = key(path, root)
    const cached = streamCache.get(id)
    if (cached) {
      setUrl(cached)
      return
    }
    let live = true
    desktop.attachments
      .streamUrl(path, root || undefined)
      .then((resolved) => {
        streamCache.set(id, resolved)
        if (live) setUrl(resolved)
      })
      .catch(() => undefined)
    return () => {
      live = false
    }
  }, [path, root])
  return url
}

export function isVideo(mime: string, path = ''): boolean {
  return mime.startsWith('video/') || /\.(mp4|webm|mov)$/i.test(path)
}

export function dimensions(width?: number, height?: number): string {
  return width && height ? `${width}×${height}` : ''
}

/** `attachments/s1/att_ab.png` -> `att_ab.png`; a generated path keeps its file name. */
export function fileName(path: string): string {
  const parts = path.split('/')
  return parts[parts.length - 1] ?? path
}

export function shortBytes(bytes: number): string {
  if (!bytes) return ''
  if (bytes < 1024) return `${bytes} B`
  if (bytes < 1024 * 1024) return `${Math.round(bytes / 1024)} KB`
  return `${(bytes / (1024 * 1024)).toFixed(1)} MB`
}
