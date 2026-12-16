// Typed desktop API. Components never call `invoke` directly and never use `fetch` here:
// one place to read, one place to mock in tests.

import { invokeHost } from './hostBridge'

export type PermissionMode = 'plan' | 'ask' | 'auto_edit'
export type ThinkingMode = 'auto' | 'on' | 'off'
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
  thinking_mode?: ThinkingMode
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
  attachments: Attachment[]
  created_at: number
}

/** Metadata for one upload or generated artefact. The bytes never enter this object. */
export interface Attachment {
  id: string
  kind: 'image' | 'video' | string
  mime: string
  rel_path: string
  name: string
  bytes: number
  width?: number
  height?: number
  pages?: number
  chars?: number
}

export type MediaAdapter = 'openai_images' | 'comfyui' | 'async_video_http' | 'local_sd_cli'
export type MediaCapability = 'image' | 'video' | 'both'

export interface MediaProvider {
  id: string
  name: string
  capability: MediaCapability
  adapter: MediaAdapter
  base_url: string
  model: string
  has_key: boolean
  has_workflow: boolean
  binary_path: string
  extra_json: string
  enabled: boolean
  is_default_image: boolean
  is_default_video: boolean
  created_at: number
  updated_at: number
}

export interface MediaProviderInput {
  id?: string
  name: string
  capability?: MediaCapability
  adapter: MediaAdapter
  base_url?: string
  api_key?: string
  model?: string
  workflow_json?: string
  binary_path?: string
  extra_json?: string
  enabled?: boolean
  is_default_image?: boolean
  is_default_video?: boolean
}

export type MediaJobStatus = 'queued' | 'running' | 'done' | 'failed' | 'canceled'

export interface MediaJob {
  id: string
  session_id: string
  turn_id: string
  provider_id: string
  kind: 'image' | 'video'
  prompt: string
  params_json: string
  status: MediaJobStatus
  progress: number
  output_rel_path: string
  output_mime: string
  error: string
  note?: string
  created_at: number
  updated_at: number
}

export interface MediaTestReport {
  ok: boolean
  adapter: string
  detail: string
  latency_ms: number
  error: string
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
  thinking_mode?: ThinkingMode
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
  media?: MediaArtifact | null
  duration_ms: number
}

/** Set by generate_image / generate_video so the chat can render the artefact inline. */
export interface MediaArtifact {
  kind: 'image' | 'video'
  rel_path: string
  mime: string
  job_id: string
  width: number
  height: number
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

export interface ContextAttachment {
  name: string
  kind: string
  mime: string
  tokens: number
  total_tokens: number
  total_chars: number
  included_chars: number
  truncated: boolean
}

export interface ContextInspect {
  context_limit: number
  reserve_output_tokens: number
  auto_compact_threshold_pct: number
  threshold_tokens: number
  total_tokens: number
  remaining_tokens: number
  used_pct: number
  cached_tokens: number
  compacted_count: number
  system_tokens: number
  tools_tokens: number
  attachments_tokens: number
  history_tokens: number
  attachments: ContextAttachment[]
  calibrated: boolean
  exact: boolean
  last_prompt_tokens: number
  model: string
}

export interface ContextCompactResult {
  compacted: boolean
  before_tokens: number
  after_tokens: number
  released_tokens: number
  compacted_count: number
  summary_chars: number
}

export interface WorkspaceEntry {
  name: string
  is_dir: boolean
  size: number
}

export interface WorkspaceSkillView {
  name: string
  description: string
  enabled: boolean
}

export interface ModifiedFileView {
  path: string
  turn_id: string
  reverted: boolean
}

export interface WorkspaceDetails {
  root: string
  entries: WorkspaceEntry[]
  total_entries: number
  conventions: string
  workspace_skills: WorkspaceSkillView[]
  modified: ModifiedFileView[]
}

export interface SearchHit {
  session_id: string
  session_title: string
  message_id: string | null
  role: string
  snippet: string
  created_at: number
}

export type Fit = 'recommended' | 'tiered_kv' | 'hybrid' | 'multi_node_pp' | 'insufficient'

export interface CatalogAdvice {
  id: string
  name: string
  family: string
  params_b: number
  quant: string
  size_gb: number
  tags: string[]
  hf_repo: string
  filename: string
  sha256: string
  downloaded: boolean
  fit: Fit
  max_seq_len: number
  recommended_ctx: number
  kv_mode: string
  tiered_kv: boolean
  tier0_blocks: number
  kv_type?: string
  context_floor?: number
  hot_experts?: number
  gpu_layers?: number
  pooled_kv_tokens?: number
  ram_kv_mb?: number
  disk_kv_mb?: number
  pp_splits: number[]
  temperature: number
  top_p: number
  headroom_gb: number
  memory_gb: number
  note: string
  capabilities: string[]
  tok_per_s: number
  calibrated: boolean
  needs_mmproj: boolean
  mmproj_filename: string
}

export interface HardwareAdvice {
  scope: 'active_profile' | 'local_machine' | string
  label: string
  vram_gb: number
  total_vram_gb: number
  ram_gb: number
  nodes: number
  unified: boolean
  bw_gbps: number
  cpu_bw_gbps?: number
  backend: string
  calibrated: boolean
  efficiency: number
  disk_free_bytes?: number
  disk_cache_budget_bytes?: number
}

export interface SceneAdvice {
  scene: string
  available: boolean
  model: CatalogAdvice | null
}

export interface CatalogView {
  hardware: HardwareAdvice
  source: string
  models: CatalogAdvice[]
  scenes: SceneAdvice[]
  mirror: string
  models_dir: string
  disk_free_bytes?: number
}

export interface CatalogUpdateResult {
  updated: boolean
  source: string
  models: number
  message: string
}

export interface DownloadProgress {
  id: string
  filename: string
  status: 'downloading' | 'paused' | 'verifying' | 'done' | 'error' | 'canceled'
  done_bytes: number
  total_bytes: number
  speed_bps: number
  error: string
  path: string
}

export interface ModelSettings {
  models_dir: string
  mirror: string
}

export interface SidecarStatus {
  running: boolean
  starting: boolean
  managed: boolean
  external: boolean
  sidecar_available: boolean
  platform: string
  hint: string
  port: number
  binary: string
  profile_id: string
  pid: number
  log: string[]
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

export interface SkillView {
  name: string
  description: string
  scope: 'global' | 'workspace'
  path: string
  enabled: boolean
}

export interface SkillDetail extends SkillView {
  body: string
}

export interface SkillSaveInput {
  scope: 'global' | 'workspace'
  name: string
  description: string
  body: string
  enabled?: boolean
}

export const desktop = {
  hostInfo: () => invokeHost<HostInfo>('host_info'),
  openExternal: (url: string) =>
    invokeHost<void>('open_external_url', { url }).catch((error) => {
      if (typeof window !== 'undefined' && /^https?:\/\//i.test(url)) {
        window.open(url, '_blank', 'noopener,noreferrer')
        return
      }
      throw error
    }),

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
    truncateFrom: (sessionId: string, messageId: string) =>
      invokeHost<number>('session_truncate_from', { sessionId, messageId }),
    deleteMessage: (sessionId: string, messageId: string) =>
      invokeHost<void>('message_delete', { sessionId, messageId }),
    exportMarkdown: (sessionId: string, path?: string) =>
      invokeHost<string>('session_export_markdown', { sessionId, path: path ?? null }),
  },

  workspace: {
    pick: () => invokeHost<string | null>('workspace_pick'),
    summary: (path: string) => invokeHost<WorkspaceSummary>('workspace_summary', { path }),
    details: (sessionId: string) =>
      invokeHost<WorkspaceDetails>('session_workspace_details', { sessionId }),
  },

  context: {
    inspect: (sessionId: string) =>
      invokeHost<ContextInspect>('session_context_inspect', { sessionId }),
    compact: (sessionId: string) =>
      invokeHost<ContextCompactResult>('session_compact_now', { sessionId }),
  },

  agent: {
    send: (sessionId: string, prompt: string, attachmentIds?: string[], skillNames?: string[]) =>
      invokeHost<string>('agent_send', {
        sessionId,
        prompt,
        attachmentIds: attachmentIds && attachmentIds.length > 0 ? attachmentIds : null,
        skillNames: skillNames && skillNames.length > 0 ? skillNames : null,
      }),
    abort: (sessionId: string) => invokeHost<boolean>('agent_cancel', { sessionId }),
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

  skills: {
    list: (workspaceRoot?: string) =>
      invokeHost<SkillView[]>('skill_list', { workspaceRoot: workspaceRoot || null }),
    read: (name: string, workspaceRoot?: string) =>
      invokeHost<SkillDetail>('skill_read', { workspaceRoot: workspaceRoot || null, name }),
    save: (input: SkillSaveInput, workspaceRoot?: string) =>
      invokeHost<SkillView>('skill_save', {
        workspaceRoot: workspaceRoot || null,
        scope: input.scope,
        name: input.name,
        description: input.description,
        body: input.body,
        enabled: input.enabled ?? null,
      }),
    remove: (scope: string, name: string, workspaceRoot?: string) =>
      invokeHost<void>('skill_delete', { workspaceRoot: workspaceRoot || null, scope, name }),
    toggle: (name: string, enabled: boolean, workspaceRoot?: string) =>
      invokeHost<void>('skill_toggle', { workspaceRoot: workspaceRoot || null, name, enabled }),
  },

  attachments: {
    /** Save a pasted data URL or a picked file path; the header decides the type. */
    save: (sessionId: string, dataBase64?: string, path?: string, name?: string) =>
      invokeHost<Attachment>('attachment_save_image', {
        sessionId,
        dataBase64: dataBase64 ?? null,
        path: path ?? null,
        name: name ?? null,
      }),
    /** Data URL for a stored attachment or a workspace-relative generated file. */
    saveFile: (sessionId: string, dataBase64?: string, path?: string, name?: string) =>
      invokeHost<Attachment>('attachment_save_file', {
        sessionId,
        dataBase64: dataBase64 ?? null,
        path: path ?? null,
        name: name ?? null,
      }),
    text: (path: string, workspaceRoot?: string) =>
      invokeHost<string>('attachment_read_text', {
        path,
        workspaceRoot: workspaceRoot ?? null,
      }),
    dataUrl: (path: string, workspaceRoot?: string) =>
      invokeHost<string>('attachment_read_data_url', {
        path,
        workspaceRoot: workspaceRoot ?? null,
      }),
    /** Same reader, named for the video surface. */
    mediaDataUrl: (path: string, workspaceRoot?: string) =>
      invokeHost<string>('media_read_data_url', {
        path,
        workspaceRoot: workspaceRoot ?? null,
      }),
    streamUrl: (path: string, workspaceRoot?: string) =>
      invokeHost<string>('media_stream_url', {
        path,
        workspaceRoot: workspaceRoot ?? null,
      }),
  },

  media: {
    providers: () => invokeHost<MediaProvider[]>('media_provider_list'),
    saveProvider: (input: MediaProviderInput) =>
      invokeHost<MediaProvider>('media_provider_save', { input }),
    removeProvider: (id: string) => invokeHost<void>('media_provider_delete', { id }),
    testProvider: (id: string) => invokeHost<MediaTestReport>('media_provider_test', { id }),
    jobs: (sessionId: string) => invokeHost<MediaJob[]>('media_job_list', { sessionId }),
    cancel: (jobId: string) => invokeHost<boolean>('media_job_cancel', { jobId }),
    generate: (sessionId: string, kind: 'image' | 'video', prompt: string) =>
      invokeHost<MediaJob>('media_generate', { sessionId, kind, prompt, width: null, height: null }),
  },

  models: {
    catalog: (scope: 'active_profile' | 'local_machine') =>
      invokeHost<CatalogView>('catalog_recommend', { scope }),
    updateCatalog: () => invokeHost<CatalogUpdateResult>('catalog_update'),
    settings: () => invokeHost<ModelSettings>('model_settings'),
    saveSettings: (modelsDir?: string | null, mirror?: string | null) =>
      invokeHost<ModelSettings>('model_settings_set', {
        modelsDir: modelsDir ?? null,
        mirror: mirror ?? null,
      }),
    pickDir: () => invokeHost<string | null>('models_dir_pick'),
    setLocalDir: (modelsDir: string) => invokeHost<string>('set_local_models_dir', { modelsDir }),
    downloads: () => invokeHost<DownloadProgress[]>('downloads_list'),
    download: (id: string) => invokeHost<string>('download_start', { id, sha256: null }),
    pauseDownload: (id: string) => invokeHost<void>('download_pause', { id }),
    cancelDownload: (id: string) => invokeHost<void>('download_cancel', { id }),
  },

  sidecar: {
    status: () => invokeHost<SidecarStatus>('sidecar_status'),
    start: () => invokeHost<SidecarStatus>('sidecar_start', { binaryPath: null, modelsDir: null, port: null }),
    stop: () => invokeHost<SidecarStatus>('sidecar_stop'),
  },

  localEngine: {
    status: () => invokeHost<SidecarStatus>('local_engine_status'),
    start: () => invokeHost<SidecarStatus>('start_local_engine', { binaryPath: null, modelsDir: null, port: null }),
    stop: () => invokeHost<SidecarStatus>('stop_local_engine'),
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
