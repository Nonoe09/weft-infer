// Typed desktop API. Components never call `invoke` directly and never use `fetch` here:
// one place to read, one place to mock in tests.

import { invokeHost } from './hostBridge'

export type PermissionMode = 'plan' | 'ask' | 'auto_edit'
export type ProfileKind = 'weft' | 'openai_compat'

export interface DesktopProfile {
  id: string
  name: string
  base_url: string
  has_key: boolean
  is_active: boolean
  kind: ProfileKind
  default_model: string
  created_at: number
  updated_at: number
}

export interface ProfileProbe {
  ok: boolean
  status: number
  health: string
  models: string[]
  context_length: number
  latency_ms: number
  error: string
}

export interface DesktopSession {
  id: string
  title: string
  profile_id: string
  model: string
  system_prompt: string
  params_json: string
  workspace_root: string
  permission_mode: PermissionMode
  created_at: number
  updated_at: number
}

export interface SessionSummary {
  id: string
  title: string
  profile_id: string
  model: string
  workspace_root: string
  permission_mode: PermissionMode
  message_count: number
  updated_at: number
}

export interface ToolCall {
  id: string
  name: string
  arguments: string
}

export interface AgentMessage {
  id: string
  session_id: string
  turn_id: string
  seq: number
  role: string
  content: string
  reasoning_content: string
  tool_calls: ToolCall[]
  tool_call_id: string
  stats_json: string
  created_at: number
}

export interface SessionDetail {
  session: DesktopSession
  messages: AgentMessage[]
}

export interface SessionPatch {
  title?: string
  profile_id?: string
  model?: string
  system_prompt?: string
  params_json?: string
  workspace_root?: string
  permission_mode?: PermissionMode
}

export interface TodoItem {
  content: string
  status: 'pending' | 'in_progress' | 'completed' | string
}

export interface ToolDiff {
  path: string
  diff: string
  added: number
  removed: number
}

export interface ToolView {
  id: string
  name: string
  args_summary: string
  status: string
  decision: string
  output: string
  diff: ToolDiff | null
  duration_ms: number
}

export interface ApprovalRequest {
  id: string
  session_id: string
  turn_id: string
  tool_name: string
  path: string
  command: string
  args_summary: string
  diff: string
  added: number
  removed: number
  trustable: boolean
}

export interface RevertReport {
  restored: string[]
  deleted: string[]
  failed: string[]
  conflicts: string[]
  already_reverted: boolean
}

export interface TurnState {
  turn_id: string
  files: number
  reverted: boolean
}

export interface ProxyEnvelope {
  status: number
  headers: Record<string, string>
  body: string
}

export interface WorkspaceSummary {
  root: string
  stack: string[]
  git_branch: string
  git_status: string[]
  docs: string[]
  entries: number
}

export interface SearchHit {
  session_id: string
  session_title: string
  message_id: string | null
  role: string
  snippet: string
  created_at: number
}

export interface HostInfo {
  product: string
  version: string
  tauri: string
  db: string
}

export type AgentEvent =
  | { type: 'turn_start'; session_id: string; turn_id: string }
  | { type: 'delta'; session_id: string; turn_id: string; kind: string; text: string }
  | { type: 'tool'; session_id: string; turn_id: string; tool: ToolView }
  | { type: 'todos'; session_id: string; todos: TodoItem[] }
  | { type: 'approval'; session_id: string; request: ApprovalRequest }
  | { type: 'compacted'; session_id: string }
  | {
      type: 'reverted'
      session_id: string
      turn_id: string
      restored: string[]
      deleted: string[]
      failed: string[]
      conflicts: string[]
      already_reverted: boolean
    }
  | {
      type: 'turn_end'
      session_id: string
      turn_id: string
      status: string
      steps: number
      compressed: boolean
      error: string
    }

export interface ProfileInput {
  id?: string
  name: string
  base_url: string
  api_key?: string
  kind?: ProfileKind
  default_model?: string
}

export interface McpServer {
  id: string
  name: string
  transport: 'stdio' | 'http'
  command: string
  args: string[]
  url: string
  env_keys: string[]
  header_keys: string[]
  has_secrets: boolean
  enabled: boolean
  created_at: number
  updated_at: number
}

export interface McpInput {
  id?: string
  name: string
  transport: 'stdio' | 'http'
  command?: string
  args?: string[]
  url?: string
  env?: Record<string, string>
  headers?: Record<string, string>
  enabled?: boolean
}

export interface McpTestReport {
  ok: boolean
  server: string
  protocol: string
  tools: string[]
  latency_ms: number
  error: string
}

export const desktop = {
  hostInfo: () => invokeHost<HostInfo>('host_info'),

  /** Tool names the next turn would advertise for a permission mode. */
  tools: (mode: PermissionMode) => invokeHost<string[]>('tool_catalog', { mode }),

  profiles: {
    list: () => invokeHost<DesktopProfile[]>('profile_list'),
    save: (input: ProfileInput) => invokeHost<DesktopProfile>('profile_save', { input }),
    remove: (id: string) => invokeHost<void>('profile_delete', { id }),
    activate: (id: string) => invokeHost<DesktopProfile>('profile_activate', { id }),
    probe: (id: string) => invokeHost<ProfileProbe>('profile_probe', { id }),
  },

  sessions: {
    list: (query?: string) => invokeHost<SessionSummary[]>('session_list', { query: query ?? null }),
    search: (query: string) => invokeHost<SearchHit[]>('session_search', { query }),
    create: () => invokeHost<DesktopSession>('session_create'),
    get: (id: string) => invokeHost<SessionDetail>('session_get', { id }),
    update: (id: string, patch: SessionPatch) => invokeHost<DesktopSession>('session_update', { id, patch }),
    remove: (id: string) => invokeHost<void>('session_delete', { id }),
    turnStates: (sessionId: string) =>
      invokeHost<TurnState[]>('session_turn_states', { sessionId }),
    snapshots: (sessionId: string, turnId: string) =>
      invokeHost<string[]>('session_snapshots', { sessionId, turnId }),
  },

  workspace: {
    pick: () => invokeHost<string | null>('workspace_pick'),
    summary: (path: string) => invokeHost<WorkspaceSummary>('workspace_summary', { path }),
  },

  agent: {
    send: (sessionId: string, prompt: string) => invokeHost<string>('agent_send', { sessionId, prompt }),
    abort: (sessionId: string) => invokeHost<void>('agent_abort', { sessionId }),
    approve: (approvalId: string, approved: boolean, trustPrefix?: string) =>
      invokeHost<boolean>('agent_approve', { approvalId, approved, trustPrefix: trustPrefix ?? null }),
    todos: (sessionId: string) => invokeHost<TodoItem[]>('agent_todos', { sessionId }),
    regenerate: (sessionId: string) => invokeHost<string>('agent_regenerate', { sessionId }),
    revert: (sessionId: string, turnId: string, force = false) =>
      invokeHost<RevertReport>('agent_revert_turn', { sessionId, turnId, force }),
  },

  mcp: {
    list: () => invokeHost<McpServer[]>('mcp_list'),
    save: (input: McpInput) => invokeHost<McpServer>('mcp_save', { input }),
    remove: (id: string) => invokeHost<void>('mcp_delete', { id }),
    test: (id: string) => invokeHost<McpTestReport>('mcp_test', { id }),
  },

  proxy: {
    request: (
      method: string,
      path: string,
      headers?: Record<string, string>,
      body?: unknown,
    ) =>
      invokeHost<ProxyEnvelope>('profile_http_request', {
        method,
        path,
        headers: headers ?? null,
        body: body ?? null,
      }),
  },
}
