// Generated from the C++ wire format. Every field here exists in a response the server
// actually emits; nothing is invented. Sources:
//   telemetry  apps/weft/serve/telemetry_snapshot.cpp + serve_system_api.cpp
//   models     apps/weft/serve/api_control.cpp (list_local_models / load / unload)
//   advisor    core/src/model_advisor.cpp (advisor_report_to_json)
//   cluster    apps/weft/serve/api_control.cpp (cluster_json)
//   chat       apps/weft/serve/api_openai.cpp + api_anthropic.cpp + api_responses.cpp

export type ModelPhase = 'empty' | 'loading' | 'ready' | 'failed'

export interface TelemetryState {
  loaded: boolean
  phase: ModelPhase
  message: string
  loading_stage: string
  last_error: string
}

export interface FidelityInfo {
  mode: 'exact' | 'approx'
  reasons: string
}

export interface PriorityQueue {
  interactive: number
  agent: number
  background: number
  waiting: number
}

export interface DeviceInfo {
  name: string
  kind: string
  bw_gbps: number
}

export interface MemoryInfo {
  ram_bytes: number
  usable_ram_bytes: number
  vram_used_mb: number
  vram_budget_mb: number
  active_step_mb: number
}

export interface KvInfo {
  blocks_free: number
  blocks_total: number
  tiering: boolean
  sparse: boolean
  disk_read_bytes: number
  swaps_out: number
  swaps_in: number
}

export interface RadixInfo {
  cached_blocks: number
  prefix_hits: number
  tokens_reused: number
  evictions: number
}

export interface SchedulerInfo {
  steps: number
  decode_steps: number
  spec_mean_accepted: number
  spec_acceptance: number
}

export interface PerfInfo {
  ttft_ms: number
  tok_s: number
  achieved_bw_gbps: number
  eta_bw: number
  /** Decode speed of requests streaming right now (0 when idle). */
  live_tok_s: number
}

export interface PerfPoint {
  at_ms: number
  ttft_ms: number
  tok_s: number
}

export interface Telemetry {
  status: string
  backend: string
  model: string
  template: string
  auth_required: boolean
  state: TelemetryState
  fidelity: FidelityInfo
  priority_queue: PriorityQueue
  device: DeviceInfo
  memory: MemoryInfo
  kv: KvInfo
  radix: RadixInfo
  scheduler: SchedulerInfo
  perf: PerfInfo
  perf_history: PerfPoint[]
}

export interface LocalModel {
  id: string
  path: string
  loaded: boolean
  model_type: string
  chat_template: string
  quant: string
  size_bytes: number
  hidden_size: number
  num_layers: number
  num_attention_heads: number
  num_key_value_heads: number
  vocab_size: number
  config_ok: boolean
}

export interface LocalModelsResponse {
  object: string
  root: string
  data: LocalModel[]
}

export interface AdvisorHardware {
  backend: string
  device: string
  budget_bytes: number
  device_bw_gbps: number
  cpu_bw_gbps: number
  pcie_gbps: number
  unified_memory: boolean
  nvme_hot_kv: boolean
}

export interface AdvisorModel {
  id: string
  repo: string
  mode: string
  safe_context: number
  resident_bytes: number
  offloaded_bytes: number
  decode_tok_s: number
  prefill_tok_s: number
}

export interface AdvisorPick {
  id: string
  mode: string
  safe_context: number
  decode_tok_s: number
  launch: string
}

export interface AdvisorReport {
  hardware: AdvisorHardware
  models: AdvisorModel[]
  picks: {
    fastest: AdvisorPick
    most_capable: AdvisorPick
    longest_context: AdvisorPick
  }
}

export interface ClusterNode {
  node_id: string
  role: string
  backend: string
  usable_memory_bytes: number
  vram_budget_bytes: number
  max_concurrency: number
  stage_begin: number
  stage_end: number
}

/** `mode` is `single` today; `link`/`session_epoch` are rendered only when present. */
export interface ClusterInfo {
  mode: 'single' | 'mesh'
  nodes: ClusterNode[]
  model: string
  session_epoch?: number
  link?: {
    decode_rtt_ms?: number
    decode_bw_bytes_per_ms?: number
    wire_flags?: number
  }
}

export interface LoadRequest {
  model_dir: string
  /** Optional per-load knobs; the server applies them to this load only. */
  vram_budget_mib?: number
  max_concurrency?: number
  kv_sparse_offload?: string
}

export interface LoadResponse {
  status: string
  model?: string
  model_dir?: string
}

export interface UnloadResponse {
  status: string
}

export type Priority = 'interactive' | 'agent' | 'background'

export interface ChatParams {
  system: string
  temperature: number
  top_p: number
  max_tokens: number
  priority: Priority
}

export interface ToolCallView {
  id: string
  name: string
  arguments: string
}

/** `weft` receipt: measured by the server, never by the UI. */
export interface Receipt {
  ttft_ms: number
  tok_s: number
  radix_reused: number
  fidelity: string
}

export interface ChatMessage {
  id: string
  role: 'user' | 'assistant'
  content: string
  reasoning: string
  toolCalls: ToolCallView[]
  receipt: Receipt | null
  stopped: boolean
  error: string
  createdAt: number
}

export interface Session {
  id: string
  title: string
  messages: ChatMessage[]
  params: ChatParams
  createdAt: number
  updatedAt: number
}

export interface ChatRequest {
  model: string
  messages: Array<{ role: 'system' | 'user' | 'assistant'; content: string }>
  stream: boolean
  max_tokens: number
  temperature: number
  top_p: number
  priority: Priority
}

/** One parsed SSE frame: `event:` name (Anthropic/Responses) plus its JSON payload. */
export interface SseFrame {
  event: string
  data: string
}

export interface Usage {
  prompt_tokens?: number
  completion_tokens?: number
  cached_tokens?: number
  total_tokens?: number
  input_tokens?: number
  output_tokens?: number
}
