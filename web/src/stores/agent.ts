// Live agent turn: streamed text, tool timeline, todo board and the pending approval.
// Events arrive from Rust (`agent:event`); nothing here is persisted — SQLite is.

import { useSyncExternalStore } from 'react'

import {
  desktop,
  type AgentEvent,
  type ApprovalRequest,
  type TodoItem,
  type ToolView,
} from '../api/desktop'
import { listenHost } from '../api/hostBridge'
import { caps, desktopStore, reloadActive, setActiveMessages, updateActiveSession } from './desktop'
import { createStore } from './createStore'

export interface AgentState {
  running: boolean
  attaching: boolean
  content: string
  reasoning: string
  tools: ToolView[]
  todos: TodoItem[]
  approval: ApprovalRequest | null
  turnId: string
  status: string
  error: string
  compressed: boolean
}

const initial: AgentState = {
  running: false,
  attaching: false,
  content: '',
  reasoning: '',
  tools: [],
  todos: [],
  approval: null,
  turnId: '',
  status: '',
  error: '',
  compressed: false,
}

export const agentStore = createStore<AgentState>(initial)

function set(update: Partial<AgentState>): void {
  agentStore.set((state) => ({ ...state, ...update }))
}

function describe(error: unknown): string {
  return error instanceof Error ? error.message : String(error)
}

let attached = false

function onEvent(event: AgentEvent): void {
  const sessionId = desktopStore.get().activeSessionId
  switch (event.type) {
    case 'turn_start':
      set({ running: true, turnId: event.turn_id, status: 'running', error: '' })
      break
    case 'delta':
      if (event.session_id !== sessionId) return
      if (event.kind === 'reasoning') set({ reasoning: agentStore.get().reasoning + event.text })
      else set({ content: agentStore.get().content + event.text })
      break
    case 'tool':
      if (event.session_id !== sessionId) return
      set({ tools: [...agentStore.get().tools.filter((t) => t.id !== event.tool.id), event.tool] })
      break
    case 'todos':
      if (event.session_id !== sessionId) return
      set({ todos: event.todos })
      break
    case 'approval':
      set({ approval: event.request })
      break
    case 'compacted':
      if (event.session_id === sessionId) set({ compressed: true })
      break
    case 'reverted':
      if (event.session_id === sessionId) void reloadActive()
      break
    case 'turn_end':
      if (event.session_id !== sessionId) return
      set({
        running: false,
        status: event.status,
        error: event.error,
        turnId: event.turn_id,
        approval: null,
        // The transcript is reloaded from SQLite; the live buffer would duplicate it.
        content: '',
        reasoning: '',
        tools: [],
        compressed: agentStore.get().compressed || event.compressed,
      })
      void reloadActive()
      break
  }
}

export async function attachAgent(): Promise<void> {
  if (!caps.isDesktop || attached) return
  attached = true
  set({ attaching: true })
  try {
    await listenHost<AgentEvent>('agent:event', onEvent)
    await listenHost<{ todos?: TodoItem[] }>('agent:todos', (payload) => {
      if (payload && Array.isArray(payload.todos)) set({ todos: payload.todos })
    })
  } finally {
    set({ attaching: false })
  }
}

async function retitle(prompt: string): Promise<void> {
  const session = desktopStore.get().session
  if (!session) return
  if (session.title !== 'New session' && session.title.trim().length > 0) return
  const title = prompt.split('\n')[0]?.slice(0, 60).trim()
  if (title) await updateActiveSession({ title })
}

export async function sendPrompt(prompt: string): Promise<void> {
  const session = desktopStore.get().session
  if (!session || agentStore.get().running) return
  const text = prompt.trim()
  if (!text) return
  set({ ...initial, running: true, status: 'starting' })
  setActiveMessages([
    ...desktopStore.get().messages,
    {
      id: `local_${Date.now()}`,
      session_id: session.id,
      turn_id: '',
      seq: Number.MAX_SAFE_INTEGER,
      role: 'user',
      content: text,
      reasoning_content: '',
      tool_calls: [],
      tool_call_id: '',
      stats_json: '{}',
      created_at: Date.now(),
    },
  ])
  try {
    await retitle(text)
    await desktop.agent.send(session.id, text)
  } catch (error) {
    set({ running: false, status: 'error', error: describe(error) })
  }
}

export async function abortTurn(): Promise<void> {
  const session = desktopStore.get().session
  if (!session) return
  try {
    await desktop.agent.abort(session.id)
    set({ status: 'aborting' })
  } catch (error) {
    set({ error: describe(error) })
  }
}

export async function resolveApproval(approved: boolean, trustPrefix?: string): Promise<void> {
  const request = agentStore.get().approval
  if (!request) return
  set({ approval: null })
  try {
    await desktop.agent.approve(request.id, approved, trustPrefix)
  } catch (error) {
    set({ error: describe(error) })
  }
}

export async function revertTurn(turnId: string): Promise<string> {
  const session = desktopStore.get().session
  if (!session) return ''
  try {
    const report = await desktop.agent.revert(session.id, turnId)
    await reloadActive()
    const summary = `restored ${report.restored.length} · deleted ${report.deleted.length}`
    return report.failed.length > 0 ? `${summary} · failed ${report.failed.length}` : summary
  } catch (error) {
    set({ error: describe(error) })
    return ''
  }
}

export function resetAgentView(): void {
  set({ ...initial })
}

/** Convenience hook so components subscribe to a single slice of the store. */
export function useAgent(): AgentState {
  return useSyncExternalStore(agentStore.subscribe, agentStore.get, agentStore.get)
}

/**
 * Tool events only carry per-turn data; the persisted transcript is the source of truth
 * after a turn ends, so live tools are cleared on the next send (see sendPrompt).
 */
export function liveTools(): ToolView[] {
  return agentStore.get().tools
}
