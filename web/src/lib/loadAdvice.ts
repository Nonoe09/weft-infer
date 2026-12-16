// Maps raw engine load failures and decision receipts to short bilingual hints.
import type { Health, LoadAdjustment } from '../api/types'
import { t } from '../i18n'

export interface LoadFeedback {
  max_seq_len?: number
  requested_max_seq_len?: number
  effective_max_seq_len?: number
  model_native_max_seq_len?: number
  max_concurrency?: number
  adjustments?: LoadAdjustment[]
}

export function fmtTokens(value: string | number | undefined): string {
  const n = typeof value === 'number' ? value : Number(value)
  if (!Number.isFinite(n) || n <= 0) return String(value ?? '')
  if (n >= 1024) {
    const k = n / 1024
    return `${Number.isInteger(k) ? k : k.toFixed(1)}K`
  }
  return String(Math.round(n))
}

function reasonOf(a: LoadAdjustment, concurrency?: number): string {
  switch (a.reason_code) {
    case 'clamped_by_native_rope':
      return t('native {n} limit', { n: fmtTokens(a.effective) })
    case 'clamped_by_vram_budget':
      return concurrency && concurrency > 0
        ? `${t('VRAM budget')} · ${t('{n} seq', { n: concurrency })}`
        : t('VRAM budget')
    case 'clamped_by_ram_budget':
      return t('RAM budget')
    case 'clamped_by_live_vram':
      return t('live VRAM clamp')
    default:
      return a.reason_code
  }
}

function describeAdjustment(a: LoadAdjustment, concurrency?: number): string {
  if (a.reason_code === 'auto_tiering_visible') return t('Tiered KV auto-enabled (VRAM headroom)')
  if (a.field === 'max_seq_len') {
    return t('context {req}→{eff} ({reason})', {
      req: fmtTokens(a.requested),
      eff: fmtTokens(a.effective),
      reason: reasonOf(a, concurrency),
    })
  }
  if (a.field === 'kv_tier0_blocks') {
    return t('Tier0 blocks {req}→{eff}', { req: a.requested, eff: a.effective })
  }
  if (a.field === 'radix_enabled') {
    return a.reason_code === 'sparse_kv_disables_radix'
      ? t('Radix off (sparse KV)')
      : t('Radix off')
  }
  if (a.field === 'vram_budget_mib' || a.field === 'ram_kv_budget_mb') {
    return t('{field} {req}→{eff} MiB ({reason})', {
      field: a.field === 'vram_budget_mib' ? t('VRAM budget') : t('RAM budget'),
      req: a.requested,
      eff: a.effective,
      reason: reasonOf(a, concurrency),
    })
  }
  return `${a.field} ${a.requested}→${a.effective}`
}

export function loadAdjustmentSummary(feedback: LoadFeedback | Health | null | undefined): string {
  if (!feedback) return ''
  const parts = (feedback.adjustments ?? []).map((a) =>
    describeAdjustment(a, feedback.max_concurrency),
  )
  const req = feedback.requested_max_seq_len ?? 0
  const eff = feedback.effective_max_seq_len ?? feedback.max_seq_len ?? 0
  if (parts.length === 0 && req >= 64 && eff > 0 && req !== eff) {
    parts.push(
      t('context {req}→{eff} ({reason})', {
        req: fmtTokens(req),
        eff: fmtTokens(eff),
        reason: t('VRAM budget'),
      }),
    )
  }
  return parts.join('; ')
}

export function loadFailureAdvice(error: string): string {
  const text = error.toLowerCase()
  if (text.includes('weight exceeds vram budget') || text.includes('weights alone')) {
    return t(
      'The model weights alone exceed the VRAM budget. Raise the budget or free GPU memory, or choose a smaller/quantized checkpoint.',
    )
  }
  if (text.includes('sparse') || text.includes('kv_sparse_offload')) {
    return t('Sparse KV int8 needs FP16 KV, no tiered KV and disables Radix.')
  }
  if (
    text.includes('vram') ||
    text.includes('budget') ||
    text.includes('exceeds') ||
    text.includes('out of memory') ||
    text.includes('insufficient')
  ) {
    return t(
      'Not enough VRAM for these weights. Enable tiered KV, lower max_seq_len, or choose a smaller/quantized model.',
    )
  }
  if (text.includes('not supported') || text.includes('unsupported') || text.includes('sparsemoe')) {
    return t(
      'This architecture or quantization is not supported by the current backend. Choose a supported GGUF or 4-bit AWQ/GPTQ checkpoint.',
    )
  }
  return t('Adjust the load options in Models (lower max_seq_len, enable tiered KV) or pick a smaller model, then retry.')
}
