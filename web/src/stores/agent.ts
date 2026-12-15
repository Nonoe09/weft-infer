// Live agent state, bucketed per session. Every event carries a session_id and is applied
// to that bucket only; switching sessions is a pure view change, so a running turn in A
// can never paint a Stop button, stream text, todo board or approval onto B.

import {
  desktop,
  type AgentEvent,
  type ApprovalRequest,
  type Attachment,
  type RevertReport,
  type TodoItem,
  type ToolView,
} from '../api/desktop'
import { listenHost } from '../api/hostBridge'
import { currentLocale } from '../i18n'
import { autoTitle, isDefaultTitle } from '../lib/title'
import { createStore, useStore } from './createStore'
import { ui } from './ui'
import {
  caps,
  desktopStore,
  reloadActive,
  renameSession,
  scheduleWorkspaceRefresh,
  setActiveMessages,
  setDesktopError,
} from './desktop'

export interface SessionAgent {
  running: boolean
  content: string
  reasoning: string
  tools: ToolView[]
  todos: TodoItem[]
  approvals: ApprovalRequest[]
  turnId: string
  status: string
  error: string
  compressed: boolean
}

export interface AgentState {
  bySession: Record<string, SessionAgent>
}

const EMPTY: SessionAgent = {
  running: false,
  content: '',
  reasoning: '',
  tools: [],
  todos: [],
  approvals: [],
  turnId: '',
  status: '',
  error: '',
  compressed: false,
}

export const agentStore = createStore<AgentState>({ bySession: {} })

const abortTimers = new Map<string, number>()

function clearAbortTimer(sessionId: string): void {
  const timer = abortTimers.get(sessionId)
  if (timer !== undefined) {
    window.clearTimeout(timer)
    abortTimers.delete(sessionId)
  }
}

/** Last-resort UI unlock: a Stop click can never leave the composer stuck in Stopping… */
function forceReset(sessionId: string, error = ''): void {
  clearAbortTimer(sessionId)
  setFor(sessionId, () => ({ ...EMPTY, error }))
  if (desktopStore.get().activeSessionId === sessionId) void reloadActive()
}

function setFor(sessionId: string, update: (state: SessionAgent) => SessionAgent): void {
  agentStore.set((state) => ({
    bySession: { ...state.bySession, [sessionId]: update(state.bySession[sessionId] ?? EMPTY) },
  }))
}

function describe(error: unknown): string {
  return error instanceof Error ? error.message : String(error)
}

let attached = false

function onEvent(event: AgentEvent): void {
  const sessionId = event.session_id
  const active = desktopStore.get().activeSessionId
  switch (event.type) {
    case 'turn_start':
      setFor(sessionId, () => ({ ...EMPTY, running: true, turnId: event.turn_id, status: 'running' }))
      break
    case 'delta':
      setFor(sessionId, (state) =>
        event.kind === 'reasoning'
          ? { ...state, reasoning: state.reasoning + event.text }
          : { ...state, content: state.content + event.text },
      )
      break
    case 'tool':
      setFor(sessionId, (state) => ({
        ...state,
        tools: [...state.tools.filter((tool) => tool.id !== event.tool.id), event.tool],
      }))
      // The workspace badge counts real files: a write changes it before the turn ends.
      if (
        event.tool.status === 'ok' &&
        (event.tool.name === 'write_file' ||
          event.tool.name === 'edit_file' ||
          event.tool.name === 'run_shell' ||
          event.tool.name.startsWith('mcp__'))
      ) {
        scheduleWorkspaceRefresh()
      }
      break
    case 'todos':
      setFor(sessionId, (state) => ({ ...state, todos: event.todos }))
      break
    case 'approval':
      setFor(sessionId, (state) =>
        state.approvals.some((request) => request.id === event.request.id)
          ? state
          : { ...state, approvals: [...state.approvals, event.request] },
      )
      break
    case 'compacted':
      setFor(sessionId, (state) => ({ ...state, compressed: true }))
      break
    case 'reverted':
      if (sessionId === active) void reloadActive()
      scheduleWorkspaceRefresh()
      break
    case 'turn_end':
      clearAbortTimer(sessionId)
      setFor(sessionId, (state) => ({
        ...state,
        running: false,
        status: event.status,
        error: event.error,
        turnId: event.turn_id,
        approvals: [],
        // The transcript is reloaded from SQLite; the live buffer would duplicate it.
        content: '',
        reasoning: '',
        tools: [],
        compressed: state.compressed || event.compressed,
      }))
      if (sessionId === active) void reloadActive()
      scheduleWorkspaceRefresh()
      break
  }
}

export async function attachAgent(): Promise<void> {
  if (!caps.isDesktop || attached) return
  attached = true
  try {
    await listenHost<AgentEvent>('agent:event', onEvent)
    await listenHost<{ session_id?: string; todos?: TodoItem[] }>('agent:todos', (payload) => {
      if (payload?.session_id && Array.isArray(payload.todos)) {
        setFor(payload.session_id, (state) => ({ ...state, todos: payload.todos ?? [] }))
      }
    })
  } catch (error) {
    // Never leave a dead event bridge silent: the UI would run turns into the void.
    attached = false
    setDesktopError(describe(error))
    return
  }
  window.addEventListener('weft:profile-switched', () => resetAllAgentViews())
}

async function retitle(sessionId: string, prompt: string): Promise<void> {
  const session = desktopStore.get().session
  if (!session || session.id !== sessionId || !isDefaultTitle(session.title)) return
  const title = autoTitle(prompt)
  if (title && title !== session.title) {
    try {
      await renameSession(sessionId, title)
    } catch {
      // Titling is cosmetic; a failure must never stop the turn from sending.
    }
  }
}

let lastAttempt: {
  sessionId: string
  prompt: string
  attachments: Attachment[]
  skills: string[]
} | null = null

export async function sendPrompt(
  prompt: string,
  attachments: Attachment[] = [],
  skillNames: string[] = [],
): Promise<void> {
  const session = desktopStore.get().session
  if (!session) return
  const current = agentStore.get().bySession[session.id]
  if (current?.running || current?.status === 'aborting') return
  const text = prompt.trim()
  if (!text) return
  lastAttempt = { sessionId: session.id, prompt: text, attachments, skills: skillNames }
  const localId = `local_${Date.now()}`
  setFor(session.id, () => ({ ...EMPTY, running: true, status: 'starting' }))
  if (desktopStore.get().activeSessionId === session.id) {
    setActiveMessages([
      ...desktopStore.get().messages,
      {
        id: localId,
        session_id: session.id,
        turn_id: '',
        seq: Number.MAX_SAFE_INTEGER,
        role: 'user',
        content: text,
        reasoning_content: '',
        tool_calls: [],
        tool_call_id: '',
        stats_json: '{}',
        attachments,
        created_at: Date.now(),
      },
    ])
  }
  try {
    await retitle(session.id, text)
    await desktop.agent.send(
      session.id,
      text,
      attachments.map((item) => item.id),
      skillNames,
    )
  } catch (error) {
    if (desktopStore.get().activeSessionId === session.id) {
      setActiveMessages(desktopStore.get().messages.filter((message) => message.id !== localId))
    }
    setFor(session.id, (state) => ({ ...state, running: false, status: 'error', error: describe(error) }))
  }
}

/** Retry after a failed turn: reuse a persisted tail user row, else resend the attempt. */
export async function retryTurn(): Promise<void> {
  const session = desktopStore.get().session
  if (!session) return
  const current = agentStore.get().bySession[session.id]
  if (current?.running || current?.status === 'aborting') return
  const messages = desktopStore.get().messages
  const last = messages[messages.length - 1]
  const attempt = lastAttempt?.sessionId === session.id ? lastAttempt : null
  const orphanUser =
    last?.role === 'user' &&
    attempt !== null &&
    last.content.trim() === attempt.prompt.trim()
  const stoppedNotice =
    last?.role === 'assistant' && last.content.startsWith('[agent stopped]')
  if (orphanUser || stoppedNotice) {
    await regenerate()
    return
  }
  if (attempt) {
    await sendPrompt(attempt.prompt, attempt.attachments, attempt.skills)
    return
  }
  await regenerate()
}

/** Re-run the previous prompt; the backend drops the old answer first. */
export async function regenerate(): Promise<void> {
  const session = desktopStore.get().session
  if (!session) return
  if (agentStore.get().bySession[session.id]?.running) return
  setFor(session.id, () => ({ ...EMPTY, running: true, status: 'starting' }))
  try {
    await desktop.agent.regenerate(session.id)
  } catch (error) {
    setFor(session.id, (state) => ({
      ...state,
      running: false,
      status: 'error',
      error: describe(error),
    }))
  }
}

export async function abortTurn(): Promise<void> {
  const session = desktopStore.get().session
  if (!session) return
  const sessionId = session.id
  const current = agentStore.get().bySession[sessionId]
  if (!current?.running || current.status === 'aborting') return
  // Lock the Stop button immediately so repeated clicks collapse into one request.
  setFor(sessionId, (state) => ({ ...state, status: 'aborting' }))
  clearAbortTimer(sessionId)
  const timer = window.setTimeout(() => {
    abortTimers.delete(sessionId)
    const now = agentStore.get().bySession[sessionId]
    if (now?.running && now.status === 'aborting') forceReset(sessionId)
  }, 1500)
  abortTimers.set(sessionId, timer)
  try {
    const active = await desktop.agent.abort(sessionId)
    if (!active) {
      forceReset(sessionId)
      return
    }
    setFor(sessionId, (state) =>
      state.running && state.status === 'aborting' ? { ...state, status: 'aborting' } : state,
    )
  } catch (error) {
    forceReset(sessionId, describe(error))
  }
}

/** Continue a reply that stopped because the model hit max_tokens. */
export async function continueTurn(): Promise<void> {
  const session = desktopStore.get().session
  if (!session) return
  const current = agentStore.get().bySession[session.id]
  if (current?.running || current?.status === 'aborting') return
  const prompt =
    currentLocale() === 'zh-CN'
      ? '请从中断处继续上一段回答，不要重复已输出的内容。'
      : 'Continue the previous answer from where it stopped without repeating.'
  await sendPrompt(prompt)
}

/** Delete flow: cancel the turn first, release its approvals, then drop the bucket. */
export async function abortSession(sessionId: string): Promise<void> {
  try {
    await desktop.agent.abort(sessionId)
  } catch {
    // The session may have no running turn; the backend abort is idempotent.
  }
  resetAgentView(sessionId)
}

export async function resolveApproval(approved: boolean, trustPrefix?: string): Promise<void> {
  const session = desktopStore.get().session
  if (!session) return
  const request = agentStore.get().bySession[session.id]?.approvals[0]
  if (!request) return
  setFor(session.id, (state) => ({
    ...state,
    approvals: state.approvals.filter((entry) => entry.id !== request.id),
  }))
  try {
    await desktop.agent.approve(request.id, approved, trustPrefix)
  } catch (error) {
    setFor(session.id, (state) => ({ ...state, error: describe(error) }))
  }
}

export async function revertTurn(turnId: string, force = false): Promise<RevertReport | null> {
  const session = desktopStore.get().session
  if (!session) return null
  try {
    const report = await desktop.agent.revert(session.id, turnId, force)
    await reloadActive()
    return report
  } catch (error) {
    setFor(session.id, (state) => ({ ...state, error: describe(error) }))
    return null
  }
}

/** Edit a user message: truncate its polluted tail, then resend the edited prompt. */
export async function editAndResendMessage(
  messageId: string,
  text: string,
  attachments: Attachment[] = [],
): Promise<void> {
  const session = desktopStore.get().session
  const clean = text.trim()
  if (!session || !clean) return
  const current = agentStore.get().bySession[session.id]
  if (current?.running || current?.status === 'aborting') return
  try {
    await desktop.sessions.truncateFrom(session.id, messageId)
    await reloadActive()
    await sendPrompt(clean, attachments)
  } catch (error) {
    ui.toast(describe(error), 'error')
  }
}

/** Remove a single persisted message row (orphan or failed bubble). */
export async function deleteMessage(messageId: string): Promise<void> {
  const session = desktopStore.get().session
  if (!session) return
  const current = agentStore.get().bySession[session.id]
  if (current?.running || current?.status === 'aborting') return
  try {
    await desktop.sessions.deleteMessage(session.id, messageId)
    await reloadActive()
  } catch (error) {
    ui.toast(describe(error), 'error')
  }
}

/** Show a persisted plan board when a session is opened (before any new turn). */
export function seedTodos(sessionId: string, todos: TodoItem[]): void {
  if (todos.length === 0) return
  setFor(sessionId, (state) => ({ ...state, todos }))
}

export function resetAgentView(sessionId: string): void {
  clearAbortTimer(sessionId)
  agentStore.set((state) => {
    const next = { ...state.bySession }
    delete next[sessionId]
    return { bySession: next }
  })
}

export function resetAllAgentViews(): void {
  for (const sessionId of abortTimers.keys()) clearAbortTimer(sessionId)
  agentStore.set(() => ({ bySession: {} }))
}

/** The active session's slice; a stable empty object keeps renders cheap. */
export function useAgent(): SessionAgent {
  const state = useStore(agentStore)
  const { activeSessionId } = useStore(desktopStore)
  return state.bySession[activeSessionId] ?? EMPTY
}
