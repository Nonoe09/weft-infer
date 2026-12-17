// Pure-browser adapter: builds the same CatalogView shape the desktop shell gets from
// Rust using the engine's own /v1/system/recommend, /v1/models/local and telemetry.
// Browser mode has no local-machine downloader, so only the active engine is addressed.

import { api } from '../../api/client'
import type {
  AdvisorModel,
  AdvisorReport,
  LocalModelsResponse,
  Telemetry,
} from '../../api/types'
import type { CatalogAdvice, CatalogView, Fit, HardwareAdvice, SceneAdvice } from '../../api/desktop'

export type MirrorPref = 'hf' | 'mirror' | 'modelscope'
const MIRROR_KEY = 'weft.console.mirror'

export function readMirrorPref(): MirrorPref {
  try {
    const value = localStorage.getItem(MIRROR_KEY)
    if (value === 'hf' || value === 'mirror' || value === 'modelscope') return value
  } catch {
    // Storage can be blocked; the default mirror still works.
  }
  return 'mirror'
}

export function writeMirrorPref(mirror: MirrorPref): void {
  try {
    localStorage.setItem(MIRROR_KEY, mirror)
  } catch {
    // Non-fatal: mirror still applies to this session's next download.
  }
}

export function nextMirror(current: string): MirrorPref {
  if (current === 'hf') return 'mirror'
  if (current === 'modelscope') return 'hf'
  return 'modelscope'
}

export function mirrorWire(mirror: string): 'hf' | 'hf-mirror' | 'modelscope' {
  if (mirror === 'hf') return 'hf'
  if (mirror === 'modelscope') return 'modelscope'
  return 'hf-mirror'
}

export function mirrorHostOf(mirror: string): string {
  if (mirror === 'hf') return 'huggingface.co'
  if (mirror === 'modelscope') return 'modelscope.cn'
  return 'hf-mirror.com'
}

/** Clipboard with a legacy fallback for insecure LAN origins (http://<SERVER_IP>). */
export async function copyText(text: string): Promise<boolean> {
  try {
    if (navigator.clipboard?.writeText) {
      await navigator.clipboard.writeText(text)
      return true
    }
  } catch {
    // Fall through to execCommand below.
  }
  try {
    const area = document.createElement('textarea')
    area.value = text
    area.style.position = 'fixed'
    area.style.opacity = '0'
    document.body.appendChild(area)
    area.select()
    const ok = document.execCommand('copy')
    document.body.removeChild(area)
    return ok
  } catch {
    return false
  }
}

interface Meta {
  name: string
  repo: string
  filename: string
  params: number
  size: number
  mmproj?: string
}

const META: Record<string, Meta> = {
  'qwen2.5-0.5b': { name: 'Qwen2.5 0.5B Instruct', repo: 'Qwen/Qwen2.5-0.5B-Instruct-GGUF', filename: 'qwen2.5-0.5b-instruct-q4_k_m.gguf', params: 0.5, size: 0.4 },
  'qwen2.5-1.5b': { name: 'Qwen2.5 1.5B Instruct', repo: 'Qwen/Qwen2.5-1.5B-Instruct-GGUF', filename: 'qwen2.5-1.5b-instruct-q4_k_m.gguf', params: 1.5, size: 1.0 },
  'qwen2.5-3b': { name: 'Qwen2.5 3B Instruct', repo: 'Qwen/Qwen2.5-3B-Instruct-GGUF', filename: 'qwen2.5-3b-instruct-q4_k_m.gguf', params: 3.0, size: 2.0 },
  'qwen2.5-7b': { name: 'Qwen2.5 7B Instruct', repo: 'Qwen/Qwen2.5-7B-Instruct-GGUF', filename: 'qwen2.5-7b-instruct-q4_k_m.gguf', params: 7.6, size: 4.7 },
  'qwen2.5-14b': { name: 'Qwen2.5 14B Instruct', repo: 'Qwen/Qwen2.5-14B-Instruct-GGUF', filename: 'qwen2.5-14b-instruct-q4_k_m.gguf', params: 14.7, size: 9.0 },
  'qwen2.5-32b': { name: 'Qwen2.5 32B Instruct', repo: 'Qwen/Qwen2.5-32B-Instruct-GGUF', filename: 'qwen2.5-32b-instruct-q4_k_m.gguf', params: 32.5, size: 20.0 },
  'qwen2.5-72b': { name: 'Qwen2.5 72B Instruct', repo: 'Qwen/Qwen2.5-72B-Instruct-GGUF', filename: 'qwen2.5-72b-instruct-q4_k_m.gguf', params: 72.7, size: 40.0 },
  'qwen3-4b': { name: 'Qwen3 4B', repo: 'Qwen/Qwen3-4B-GGUF', filename: 'Qwen3-4B-Q4_K_M.gguf', params: 4.0, size: 2.5 },
  'qwen3-8b': { name: 'Qwen3 8B', repo: 'Qwen/Qwen3-8B-GGUF', filename: 'Qwen3-8B-Q4_K_M.gguf', params: 8.2, size: 5.0 },
  'qwen3-14b': { name: 'Qwen3 14B', repo: 'Qwen/Qwen3-14B-GGUF', filename: 'Qwen3-14B-Q4_K_M.gguf', params: 14.8, size: 9.3 },
  'qwen3-32b': { name: 'Qwen3 32B', repo: 'Qwen/Qwen3-32B-GGUF', filename: 'Qwen3-32B-Q4_K_M.gguf', params: 32.8, size: 20.5 },
  'qwen3-30b-a3b': { name: 'Qwen3 30B-A3B', repo: 'Qwen/Qwen3-30B-A3B-GGUF', filename: 'Qwen3-30B-A3B-Q4_K_M.gguf', params: 30.5, size: 18.6 },
  'qwen3-235b-a22b': { name: 'Qwen3 235B-A22B', repo: 'Qwen/Qwen3-235B-A22B-GGUF', filename: 'Qwen3-235B-A22B-Q4_K_M.gguf', params: 235.0, size: 122.0 },
  'qwen2.5-vl-7b': { name: 'Qwen2.5-VL 7B Instruct', repo: 'ggml-org/Qwen2.5-VL-7B-Instruct-GGUF', filename: 'Qwen2.5-VL-7B-Instruct-Q4_K_M.gguf', params: 7.6, size: 5.6, mmproj: 'mmproj-Qwen2.5-VL-7B-Instruct-f16.gguf' },
  'qwen2.5-coder-7b': { name: 'Qwen2.5 Coder 7B Instruct', repo: 'Qwen/Qwen2.5-Coder-7B-Instruct-GGUF', filename: 'qwen2.5-coder-7b-instruct-q4_k_m.gguf', params: 7.6, size: 4.7 },
  'qwen2.5-coder-14b': { name: 'Qwen2.5 Coder 14B Instruct', repo: 'Qwen/Qwen2.5-Coder-14B-Instruct-GGUF', filename: 'qwen2.5-coder-14b-instruct-q4_k_m.gguf', params: 14.7, size: 9.0 },
  'deepseek-r1-distill-qwen-7b': { name: 'DeepSeek-R1 Distill Qwen 7B', repo: 'bartowski/DeepSeek-R1-Distill-Qwen-7B-GGUF', filename: 'DeepSeek-R1-Distill-Qwen-7B-Q4_K_M.gguf', params: 7.6, size: 4.7 },
  'deepseek-r1-distill-qwen-14b': { name: 'DeepSeek-R1 Distill Qwen 14B', repo: 'bartowski/DeepSeek-R1-Distill-Qwen-14B-GGUF', filename: 'DeepSeek-R1-Distill-Qwen-14B-Q4_K_M.gguf', params: 14.7, size: 9.0 },
}

const FIT_ORDER: Record<Fit, number> = { recommended: 0, tiered_kv: 1, hybrid: 2, multi_node_pp: 3, insufficient: 4 }

function fitOf(model: AdvisorModel): Fit {
  if (model.mode === 'FullResident') return 'recommended'
  if (model.mode === 'TieredLongContext') return 'tiered_kv'
  if (model.mode === 'HybridOffload' || model.mode === 'HeteroMoE') return 'hybrid'
  return 'insufficient'
}

function parsedParams(id: string): number {
  const match = id.match(/(\d+(?:\.\d+)?)b/)
  return match ? Number(match[1]) : 0
}

function localFileSet(local: LocalModelsResponse | null): Set<string> {
  const files = new Set<string>()
  for (const item of local?.data ?? []) {
    files.add(item.id)
    files.add(item.path)
    const base = item.path.split('/').filter(Boolean).pop()
    if (base) files.add(base)
    if (item.mmproj) files.add(item.mmproj)
    if (item.id.includes('/')) {
      const tail = item.id.split('/').pop()
      if (tail) files.add(tail)
    }
  }
  return files
}

function hasFile(files: Set<string>, name: string): boolean {
  if (!name) return false
  if (files.has(name)) return true
  for (const value of files) {
    if (value.endsWith(`/${name}`)) return true
  }
  return false
}

function toAdvice(model: AdvisorModel, meta: Meta | undefined, files: Set<string>, calibrated: boolean): CatalogAdvice {
  const filename = meta?.filename ?? `${model.id}.gguf`
  const quant = meta ? 'Q4_K_M' : 'Q4_K_M'
  const name = `${meta?.name ?? model.id} (${quant})`
  const mmproj = model.mmproj_filename || meta?.mmproj || ''
  const needsMmproj = Boolean(model.needs_mmproj && mmproj)
  const downloaded = hasFile(files, filename) && (!needsMmproj || hasFile(files, mmproj))
  const recommendedCtx = model.safe_context_q8 ?? model.recommended_ctx ?? model.safe_context ?? 0
  const sizeGb = meta?.size ?? (model.resident_bytes + model.offloaded_bytes) / 1e9
  return {
    id: model.id,
    name,
    family: meta?.name.split(' ')[0] ?? model.repo.split('/')[0] ?? 'GGUF',
    params_b: meta?.params ?? parsedParams(model.id),
    quant,
    size_gb: sizeGb,
    tags: model.capabilities ?? [],
    hf_repo: meta?.repo ?? model.repo,
    filename,
    sha256: '',
    downloaded,
    fit: fitOf(model),
    max_seq_len: model.max_seq_len ?? recommendedCtx,
    recommended_ctx: recommendedCtx,
    kv_mode: model.kv_mode ?? 'resident',
    tiered_kv: Boolean(model.tiered_kv),
    tier0_blocks: model.tier0_blocks ?? 0,
    kv_type: model.kv_type ?? 'q8_0',
    context_floor: model.context_floor,
    hot_experts: model.hot_experts,
    gpu_layers: model.gpu_layers,
    pooled_kv_tokens: model.pooled_kv_tokens,
    ram_kv_mb: model.ram_kv_mb,
    disk_kv_mb: model.disk_kv_mb,
    pp_splits: [],
    temperature: 0.7,
    top_p: 0.9,
    headroom_gb: 0,
    memory_gb: sizeGb,
    note: model.mode,
    capabilities: model.capabilities ?? [],
    tok_per_s: model.decode_tok_s,
    calibrated: calibrated || Boolean(model.calibrated),
    needs_mmproj: needsMmproj,
    mmproj_filename: mmproj,
  }
}

export function buildBrowserView(
  report: AdvisorReport,
  local: LocalModelsResponse | null,
  telemetry: Telemetry | null,
  mirror: MirrorPref,
): CatalogView {
  const files = localFileSet(local)
  const calibrated = Boolean(report.hardware.calibrated || report.calibration?.calibrated)
  const models = report.models
    .map((model) => toAdvice(model, META[model.id], files, calibrated))
    .sort((a, b) => FIT_ORDER[a.fit] - FIT_ORDER[b.fit] || b.params_b - a.params_b)
  const byId = new Map(models.map((model) => [model.id, model]))
  const scenes: SceneAdvice[] = (report.scenes ?? []).map((scene) => {
    const id = scene.model_id ?? scene.id ?? ''
    const model = byId.get(id) ?? null
    return { scene: scene.scene, available: Boolean(scene.available && model), model }
  })
  const hardware: HardwareAdvice = {
    scope: 'active_profile',
    label: report.hardware.device || telemetry?.device.name || 'Weft',
    vram_gb: report.hardware.budget_bytes / (1024 ** 3),
    total_vram_gb: report.hardware.budget_bytes / (1024 ** 3),
    ram_gb: (telemetry?.memory.ram_bytes ?? 0) / 1e9,
    nodes: 1,
    unified: report.hardware.unified_memory,
    bw_gbps: report.hardware.device_bw_gbps,
    cpu_bw_gbps: report.hardware.cpu_bw_gbps,
    backend: report.hardware.backend,
    calibrated,
    efficiency: report.calibration?.efficiency ?? report.hardware.empirical_bw_efficiency ?? 0,
    disk_free_bytes: telemetry?.disk_free_bytes ?? report.hardware.disk_free_bytes ?? 0,
    disk_cache_budget_bytes: report.hardware.disk_cache_budget_bytes,
  }
  return {
    hardware,
    source: 'built-in',
    models,
    scenes,
    mirror,
    models_dir: local?.root || telemetry?.models_dir || '',
    disk_free_bytes: telemetry?.disk_free_bytes ?? 0,
  }
}

export async function loadBrowserCatalog(mirror: MirrorPref): Promise<CatalogView> {
  const [report, local, telemetry] = await Promise.all([
    api.recommend(),
    api.localModels().catch(() => null),
    api.telemetry().catch(() => null),
  ])
  return buildBrowserView(report, local, telemetry, mirror)
}
