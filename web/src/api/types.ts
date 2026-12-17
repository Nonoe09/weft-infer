// Generated from the C++ wire format. Every field here exists in a response the server
// actually emits; nothing is invented. Sources:
//   telemetry  apps/weft/serve/telemetry_snapshot.cpp + serve_system_api.cpp
//   models     apps/weft/serve/api_control.cpp (list_local_models / load / unload)
//   advisor    core/src/model_advisor.cpp (advisor_report_to_json)
//   cluster    apps/weft/serve/api_cluster.cpp (build_cluster_json + connect/disconnect)
//   chat       apps/weft/serve/api_openai.cpp + api_anthropic.cpp + api_responses.cpp

export type ModelPhase = 'empty' | 'loading' | 'ready' | 'failed'

export interface LoadingInfo {
  active: boolean
  target_model: string
  stage: string
  progress: number
  elapsed_ms: number
  error: string
}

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

export interface GpuCardInfo {
  id: number
  name: string
  sm: string
  total_vram_bytes: number
  free_vram_bytes: number
  bandwidth_gbps: number
  p2p_peers: number[]
  eligible: boolean
  exclude_reason: string
}

export interface MultiGpuStageTelemetry {
  stage_index: number
  device_id: number
  layer_start: number
  layer_end: number
  vram_used_mb: number
  hot_expert_slots: number
  hot_expert_hits: number
  cold_expert_evals: number
  hot_migrations: number
}

export interface MultiGpuTelemetry {
  active: boolean
  virtual_multi_stage: boolean
  lm_head_returns_to_stage0: boolean
  link_mode: string
  stage_count: number
  stages: MultiGpuStageTelemetry[]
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
  prefill_slots?: number
  decode_slots?: number
  active_slots?: number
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

export interface LoadAdjustment {
  field: string
  requested: string
  effective: string
  reason_code: string
  detail: string
}

export interface ContextInfo {
  max_seq_len: number
  requested_max_seq_len?: number
  effective_max_seq_len?: number
  model_max_context: number
  model_native_max_seq_len?: number
  max_concurrency?: number
  rope_extended?: boolean
  thinking_default?: boolean
  ram_kv_budget_mb?: number
  kv_sparse_topk?: number
  kv_quant?: string
  kv_tiered: boolean
  kv_tier0_blocks: number
  radix_enabled: boolean
  adjustments?: LoadAdjustment[]
}

export interface OffloadInfo {
  active: boolean
  gpu_layers: number
  total_layers: number
  ram_weights_mb: number
}

export interface Telemetry {
  status: string
  backend: string
  model: string
  template: string
  auth_required: boolean
  models_dir?: string
  disk_free_bytes?: number
  models_disk_free_bytes?: number
  vision?: boolean
  thinking?: boolean
  thinking_default?: boolean
  version?: string
  vision_backend?: string
  vision_encode_ms?: number
  state: TelemetryState
  fidelity: FidelityInfo
  priority_queue: PriorityQueue
  device: DeviceInfo
  memory: MemoryInfo
  kv: KvInfo
  context: ContextInfo
  radix: RadixInfo
  scheduler: SchedulerInfo
  perf: PerfInfo
  perf_history: PerfPoint[]
  loading?: LoadingInfo
  offload?: OffloadInfo
  gpu_count?: number
  gpus?: GpuCardInfo[]
  multi_gpu?: MultiGpuTelemetry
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
  max_context?: number
  config_ok: boolean
  vision?: boolean
  thinking?: boolean
  has_mmproj?: boolean
  mmproj?: string
}

export interface LocalModelsResponse {
  object: string
  root: string
  data: LocalModel[]
}

export type RemoteDownloadStatus =
  | 'queued'
  | 'downloading'
  | 'partial'
  | 'completed'
  | 'failed'
  | 'cancelled'

export interface RemoteDownloadTask {
  id: string
  task_id?: string
  model_id?: string
  repo_id?: string
  filename: string
  mmproj_filename?: string
  mirror?: string
  status: string
  downloaded_bytes?: number
  done_bytes?: number
  total_bytes: number
  speed_bps: number
  error: string
  error_code?: string
  models_dir: string
  path?: string
}

export interface RemoteDownloadsResponse {
  object?: string
  models_dir: string
  disk_free_bytes: number
  data: RemoteDownloadTask[]
}

export interface RemoteDownloadRequest {
  repo_id: string
  filename: string
  mmproj_filename?: string
  mirror?: 'hf' | 'hf-mirror' | 'modelscope'
  model_id?: string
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
  disk_free_bytes?: number
  disk_cache_budget_bytes?: number
  calibrated?: boolean
  empirical_bw_efficiency?: number
  gpu_count?: number
  gpus?: GpuCardInfo[]
}

export interface AdvisorModel {
  id: string
  repo: string
  mode: string
  safe_context: number
  safe_context_q8?: number
  max_seq_len?: number
  recommended_ctx?: number
  kv_mode?: string
  kv_type?: string
  context_floor?: number
  tiered_kv?: boolean
  tier0_blocks?: number
  hot_experts?: number
  gpu_layers?: number
  pooled_kv_tokens?: number
  ram_kv_mb?: number
  disk_kv_mb?: number
  resident_bytes: number
  offloaded_bytes: number
  decode_tok_s: number
  prefill_tok_s: number
  calibrated?: boolean
  capabilities?: string[]
  vision?: boolean
  needs_mmproj?: boolean
  mmproj_filename?: string
}

export interface AdvisorScene {
  scene: string
  available: boolean
  id?: string
  model_id?: string
  mode?: string
  kv_mode?: string
  recommended_ctx?: number
  decode_tok_s?: number
  calibrated?: boolean
  needs_mmproj?: boolean
  mmproj_filename?: string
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
  calibration?: { calibrated?: boolean; efficiency?: number }
  models: AdvisorModel[]
  scenes?: AdvisorScene[]
  picks: {
    fastest: AdvisorPick
    most_capable: AdvisorPick
    longest_context: AdvisorPick
  }
}

// ---- GET /health (public) : build_health_json in apps/weft/serve_system_api.cpp

export interface Health {
  status: string
  version?: string
  max_seq_len: number
  effective_max_seq_len?: number
  requested_max_seq_len?: number
  model_native_max_seq_len?: number
  max_concurrency?: number
  rope_extended?: boolean
  ram_kv_budget_mb?: number
  kv_sparse_topk?: number
  kv_quant?: string
  adjustments?: LoadAdjustment[]
  backend: string
  model: string
  vision?: boolean
  thinking?: boolean
  thinking_default?: boolean
  vram_used_mb: number
  vram_budget_mb: number
  kv_blocks_free: number
  kv_blocks_total: number
  kv_tiering_active: boolean
  auth_required: boolean
  cluster_mode: string
  kv_sparse_active: boolean
  kv_disk_read_bytes: number
  kv_swaps_out: number
  kv_swaps_in: number
  radix_cached_blocks: number
  radix_prefix_hits: number
  radix_tokens_reused: number
  radix_evictions: number
  scheduler_steps: number
  decode_steps: number
  spec_mean_accepted_len: number
  spec_acceptance_rate: number
  loading?: LoadingInfo
  offload?: OffloadInfo
  gpu_count?: number
  gpus?: GpuCardInfo[]
  multi_gpu?: MultiGpuTelemetry
}

// ---- GET /v1/system/cluster : build_cluster_json in serve/api_cluster.cpp

/** `mode_name()` in api_cluster.cpp: RuntimeMode + PpHeadStats::degraded. */
export type ClusterMode = 'single_node' | 'hetero_pp_active' | 'degraded_local'

export interface ClusterLocalNode {
  device: string
  backend: string
  layer_begin: number
  layer_end: number
  total_layers: number
  has_embed: boolean
  has_lm_head: boolean
  vram_used_mb: number
  step_ms: number
}

export interface ClusterPeerNode {
  host: string
  port: number
  device: string
  backend: string
  layer_begin: number
  layer_end: number
  has_embed: boolean
  has_lm_head: boolean
  tail_step_ms: number
  alive: boolean
}

export interface ClusterLink {
  bandwidth_mbps: number
  rtt_p50_ms: number
  rtt_p95_ms: number
  active_codec: string
  last_payload_bytes: number
  int8_saved_ratio: number
  hmac_ms: number
}

export interface ClusterRecovery {
  last_fault: string
  recovery_ms: number
  replayed_tokens: number
  degraded: boolean
}

/** `peer_node` is `null` until a tail has been attached. */
export interface ClusterInfo {
  mode: ClusterMode
  state: ModelPhase
  loading_stage: string
  model: string
  model_dir: string
  session_epoch: number
  split: number
  policy: string
  wire_codec: string
  local_node: ClusterLocalNode
  peer_node: ClusterPeerNode | null
  link: ClusterLink
  recovery: ClusterRecovery
}

// ---- POST /v1/cluster/{connect,disconnect} : handle_cluster_request

export type ClusterPolicy = 'balanced' | 'capacity'
export type ClusterWireCodec = 'auto' | 'fp16' | 'int8'
export type ClusterBackend = 'auto' | 'cpu' | 'metal' | 'cuda'

export interface ClusterConnectRequest {
  model_dir: string
  peer_host: string
  peer_port: number
  psk: string
  split?: string
  policy?: ClusterPolicy
  wire_codec?: ClusterWireCodec
  backend?: ClusterBackend
  vram_budget_mib?: number
}

export interface ClusterConnectResponse {
  status: string
  model_dir: string
  peer: string
}

export interface ClusterDisconnectResponse {
  status: string
}

export interface LoadRequest {
  model_dir: string
  /** Optional per-load knobs; the server applies them to this load only. */
  vram_budget_mib?: number
  max_concurrency?: number
  kv_sparse_offload?: string
  kv_sparse_topk?: number
  /** 0/absent = auto (server derives from the model limit and the KV budget). */
  max_seq_len?: number
  allow_extended_context?: boolean
  rope_scaling?: string
  speculative?: string
  kv_tiered?: boolean
  kv_tier0_blocks?: number
  ram_kv_budget_mb?: number
  kv_cache_dir?: string
  kv_type?: string
  gpu_layers?: number
  hot_experts?: number
  /** auto | on | off (or boolean); selects thinking mode for this load. */
  thinking?: string | boolean
}

export interface LoadResponse {
  status: string
  model?: string
  model_dir?: string
  backend?: string
  requested_max_seq_len?: number
  effective_max_seq_len?: number
  model_native_max_seq_len?: number
  max_concurrency?: number
  kv_quant?: string
  kv_tiered?: boolean
  kv_tier0_blocks?: number
  rope_extended?: boolean
  thinking_mode?: string
  thinking_default?: boolean
  vram_budget_mib?: number
  adjustments?: LoadAdjustment[]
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
