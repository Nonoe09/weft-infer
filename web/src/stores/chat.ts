// Multi-session chat state. Sessions and their parameters live in localStorage; the
// streaming itself is owned by an AbortController so Stop cancels the server request.

import { ApiError } from '../api/client'
import { streamSse } from '../api/sse'
import type { ChatMessage, ChatParams, ChatRequest, Priority, Session } from '../api/types'
import { createStore } from './createStore'

const KEY = 'weft.console.sessions.v1'
const MAX_SESSIONS = 40

export interface ChatState {
  sessions: Session[]
  activeId: string
  streamingId: string
  error: string
}

export const defaultParams = (): ChatParams => ({
  system: 'You are a helpful assistant.',
  temperature: 0.7,
  top_p: 0.95,
  max_tokens: 512,
  priority: 'agent',
})

function makeId(prefix: string): string {
  return `${prefix}_${Date.now().toString(36)}_${Math.random().toString(36).slice(2, 7)}`
}

function newSession(): Session {
  const now = Date.now()
  return {
    id: makeId('s'),
    title: 'New session',
    messages: [],
    params: defaultParams(),
    createdAt: now,
    updatedAt: now,
  }
}

function load(): ChatState {
  try {
    const raw = localStorage.getItem(KEY)
    if (raw) {
      const parsed = JSON.parse(raw) as { sessions?: Session[]; activeId?: string }
      const sessions = Array.isArray(parsed.sessions) ? parsed.sessions : []
      if (sessions.length > 0) {
        const activeId =
          parsed.activeId && sessions.some((s) => s.id === parsed.activeId)
            ? parsed.activeId
            : sessions[0]!.id
        return { sessions, activeId, streamingId: '', error: '' }
      }
    }
  } catch {
    // Corrupt storage must never brick the console: fall through to a fresh session.
  }
  const first = newSession()
  return { sessions: [first], activeId: first.id, streamingId: '', error: '' }
}

export const chatStore = createStore<ChatState>(load())

let saveTimer: number | null = null

function writeStorage(sessions: Session[], activeId: string): void {
  let list = sessions.slice(0, MAX_SESSIONS)
  for (;;) {
    try {
      localStorage.setItem(KEY, JSON.stringify({ sessions: list, activeId }))
      return
    } catch {
      // Quota exhausted: shed the oldest sessions and try again. The in-memory session
      // stays intact, so the console never dies on a full disk.
      if (list.length <= 1) return
      list = list.slice(0, Math.max(1, Math.floor(list.length / 2)))
    }
  }
}

function persist(): void {
  if (saveTimer !== null) return
  saveTimer = window.setTimeout(() => {
    saveTimer = null
    const { sessions, activeId } = chatStore.get()
    writeStorage(sessions, activeId)
  }, 250)
}

function patchSession(id: string, patch: (session: Session) => Session): void {
  chatStore.set((s) => ({
    ...s,
    sessions: s.sessions.map((session) =>
      session.id === id ? { ...patch(session), updatedAt: Date.now() } : session,
    ),
  }))
  persist()
}

function patchMessage(sessionId: string, messageId: string, patch: Partial<ChatMessage>): void {
  patchSession(sessionId, (session) => ({
    ...session,
    messages: session.messages.map((m) => (m.id === messageId ? { ...m, ...patch } : m)),
  }))
}

function messageById(sessionId: string, messageId: string): ChatMessage | undefined {
  const session = chatStore.get().sessions.find((entry) => entry.id === sessionId)
  return session?.messages.find((message) => message.id === messageId)
}

function active(): Session {
  const state = chatStore.get()
  return state.sessions.find((s) => s.id === state.activeId) ?? state.sessions[0] ?? newSession()
}

let controller: AbortController | null = null

interface OpenAiDelta {
  content?: string
  reasoning_content?: string
  tool_calls?: Array<{ index?: number; function?: { name?: string; arguments?: string } }>
}

interface OpenAiChunk {
  choices?: Array<{ delta?: OpenAiDelta; finish_reason?: string | null }>
  weft?: { ttft_ms: number; tok_s: number; radix_reused: number; fidelity: string }
}

function applyChunk(sessionId: string, messageId: string, chunk: OpenAiChunk, current: ChatMessage): void {
  const choice = chunk.choices?.[0]
  const delta = choice?.delta
  let { content, reasoning } = current
  let toolCalls = current.toolCalls
  if (typeof delta?.content === 'string' && delta.content.length > 0) {
    content += delta.content
  }
  if (typeof delta?.reasoning_content === 'string' && delta.reasoning_content.length > 0) {
    reasoning += delta.reasoning_content
  }
  if (Array.isArray(delta?.tool_calls)) {
    toolCalls = toolCalls.map((call) => ({ ...call }))
    for (const entry of delta.tool_calls) {
      const index = entry.index ?? 0
      while (toolCalls.length <= index) {
        toolCalls.push({ id: makeId('call'), name: '', arguments: '' })
      }
      const target = toolCalls[index]!
      target.name = entry.function?.name ?? target.name
      target.arguments += entry.function?.arguments ?? ''
    }
  }
  patchMessage(sessionId, messageId, {
    content,
    reasoning,
    toolCalls,
    receipt: chunk.weft ?? current.receipt,
  })
}

async function runCompletion(session: Session, assistantId: string, model: string): Promise<void> {
  const request: ChatRequest = {
    model,
    messages: [
      ...(session.params.system.trim().length > 0
        ? [{ role: 'system' as const, content: session.params.system }]
        : []),
      ...session.messages
        .filter((m) => m.id !== assistantId)
        .map((m) => ({ role: m.role, content: m.content })),
    ],
    stream: true,
    max_tokens: session.params.max_tokens,
    temperature: session.params.temperature,
    top_p: session.params.top_p,
    priority: session.params.priority,
  }
  controller = new AbortController()
  chatStore.set((s) => ({ ...s, streamingId: assistantId, error: '' }))
  let sawContent = false
  try {
    await streamSse('/v1/chat/completions', request, {
      signal: controller.signal,
      onFrame: (frame) => {
        if (frame.event === 'done') return
        let chunk: OpenAiChunk
        try {
          chunk = JSON.parse(frame.data) as OpenAiChunk
        } catch {
          return
        }
        const message = messageById(session.id, assistantId)
        if (!message) return
        if (chunk.choices?.[0]?.delta?.content) sawContent = true
        applyChunk(session.id, assistantId, chunk, message)
      },
    })
  } catch (err) {
    if (err instanceof DOMException && err.name === 'AbortError') {
      patchMessage(session.id, assistantId, { stopped: true })
    } else {
      const message = err instanceof ApiError ? err.message : 'stream failed'
      patchMessage(session.id, assistantId, { error: message })
      chatStore.set((s) => ({ ...s, error: message }))
    }
  } finally {
    controller = null
    const done = messageById(session.id, assistantId)
    if (done && !done.content && !done.error) {
      patchMessage(session.id, assistantId, { stopped: !sawContent })
    }
    chatStore.set((s) => ({ ...s, streamingId: '' }))
    persist()
  }
}

export const chat = {
  newSession: (): void => {
    const session = newSession()
    chatStore.set((s) => ({ ...s, sessions: [session, ...s.sessions], activeId: session.id }))
    persist()
  },
  select: (id: string): void => chatStore.set((s) => ({ ...s, activeId: id, error: '' })),
  rename: (id: string, title: string): void =>
    patchSession(id, (session) => ({ ...session, title: title.trim() || session.title })),
  remove: (id: string): void => {
    chatStore.set((s) => {
      const sessions = s.sessions.filter((session) => session.id !== id)
      if (sessions.length === 0) {
        const fresh = newSession()
        return { ...s, sessions: [fresh], activeId: fresh.id }
      }
      const activeId = s.activeId === id ? sessions[0]!.id : s.activeId
      return { ...s, sessions, activeId }
    })
    persist()
  },
  updateParams: (patch: Partial<ChatParams>): void =>
    patchSession(active().id, (session) => ({ ...session, params: { ...session.params, ...patch } })),
  setPriority: (priority: Priority): void => chat.updateParams({ priority }),
  stop: (): void => {
    controller?.abort()
  },
  send: async (text: string, model: string): Promise<void> => {
    const trimmed = text.trim()
    if (trimmed.length === 0 || chatStore.get().streamingId) return
    const session = active()
    const now = Date.now()
    const user: ChatMessage = {
      id: makeId('m'),
      role: 'user',
      content: trimmed,
      reasoning: '',
      toolCalls: [],
      receipt: null,
      stopped: false,
      error: '',
      createdAt: now,
    }
    const assistant: ChatMessage = { ...user, id: makeId('m'), role: 'assistant', content: '', createdAt: now + 1 }
    patchSession(session.id, (s) => ({
      ...s,
      title: s.messages.length === 0 ? trimmed.slice(0, 48) : s.title,
      messages: [...s.messages, user, assistant],
    }))
    await runCompletion({ ...session, messages: [...session.messages, user, assistant] }, assistant.id, model)
  },
  regenerate: async (model: string): Promise<void> => {
    if (chatStore.get().streamingId) return
    const session = active()
    const lastUserIndex = session.messages.map((m) => m.role).lastIndexOf('user')
    if (lastUserIndex < 0) return
    const lastUser = session.messages[lastUserIndex]!
    const kept = session.messages.slice(0, lastUserIndex + 1)
    const assistant: ChatMessage = {
      ...lastUser,
      id: makeId('m'),
      role: 'assistant',
      content: '',
      reasoning: '',
      toolCalls: [],
      receipt: null,
      stopped: false,
      error: '',
      createdAt: Date.now(),
    }
    patchSession(session.id, (s) => ({
      ...s,
      messages: [...kept, assistant],
    }))
    await runCompletion({ ...session, messages: [...kept, assistant] }, assistant.id, model)
  },
  clearError: (): void => chatStore.set((s) => ({ ...s, error: '' })),
}
