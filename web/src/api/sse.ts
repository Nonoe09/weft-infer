import { authHeaders } from './auth'
import { ApiError, reportStatus } from './client'
import { absoluteUrl } from './hostBridge'
import type { SseFrame } from './types'

export interface SseOptions {
  signal: AbortSignal
  onFrame: (frame: SseFrame) => void
}

async function failureMessage(response: Response): Promise<string> {
  try {
    const text = await response.text()
    const parsed = JSON.parse(text) as { error?: { message?: string } }
    return parsed.error?.message ?? `HTTP ${response.status}`
  } catch {
    return `HTTP ${response.status}`
  }
}

/**
 * POSTs a JSON body and consumes the SSE stream frame by frame. The stream is bound to
 * the caller's AbortController: aborting cancels the socket and the server-side
 * generation, which is what the Stop button relies on.
 */
export async function streamSse(
  path: string,
  body: unknown,
  { signal, onFrame }: SseOptions,
): Promise<void> {
  const response = await fetch(absoluteUrl(path), {
    method: 'POST',
    headers: {
      'Content-Type': 'application/json',
      Accept: 'text/event-stream',
      ...authHeaders(),
    },
    body: JSON.stringify({ ...(body as object), stream: true }),
    signal,
  })
  reportStatus(response.status)
  if (!response.ok) throw new ApiError(response.status, await failureMessage(response))
  if (!response.body) throw new ApiError(0, 'This browser cannot stream responses')

  const reader = response.body.getReader()
  const decoder = new TextDecoder()
  let buffer = ''

  const flush = (raw: string): void => {
    let event = ''
    const data: string[] = []
    for (const line of raw.split(/\r?\n/)) {
      if (line.startsWith('event:')) event = line.slice(6).trim()
      else if (line.startsWith('data:')) data.push(line.slice(5).trimStart())
    }
    if (data.length === 0) return
    const payload = data.join('\n')
    if (payload === '[DONE]') {
      onFrame({ event: 'done', data: payload })
      return
    }
    onFrame({ event, data: payload })
  }

  let terminal = false
  for (;;) {
    const { value, done } = await reader.read()
    if (done) break
    buffer += decoder.decode(value, { stream: true })
    for (;;) {
      const split = buffer.search(/\r?\n\r?\n/)
      if (split < 0) break
      const raw = buffer.slice(0, split)
      buffer = buffer.slice(split).replace(/^\r?\n\r?\n/, '')
      flush(raw)
      terminal = isTerminal(raw)
      if (terminal) break
    }
    if (terminal) break
  }
  buffer += decoder.decode()
  if (buffer.trim().length > 0) flush(buffer)
  if (terminal) {
    // The sentinel ended the turn. Drain briefly so the browser sees a completed body
    // (the server sends the chunked terminator and closes); only force-cancel if the
    // connection is still open, which would otherwise show up as an aborted request.
    const deadline = Date.now() + 1500
    try {
      for (;;) {
        if (Date.now() > deadline) {
          await reader.cancel()
          break
        }
        const { done } = await reader.read()
        if (done) break
      }
    } catch {
      // draining is best effort
    }
  }
}

/** Protocol-specific end-of-stream sentinels; the connection is not required to close. */
function isTerminal(raw: string): boolean {
  if (raw.includes('[DONE]')) return true
  return raw.includes('"type":"message_stop"') || raw.includes('"type":"response.completed"')
}
