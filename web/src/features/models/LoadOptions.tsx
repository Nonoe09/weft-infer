import { isImeComposing } from '../../lib/ime'
import { fmtTokens } from '../../lib/loadAdvice'
import { useState } from 'react'

import type { LocalModel } from '../../api/types'
import { Button, Field, Select, TextInput } from '../../components/controls'
import { useI18n } from '../../i18n'
import { useStore } from '../../stores/createStore'
import { loadModel } from '../../stores/catalog'
import { telemetryStore } from '../../stores/telemetry'

const CONTEXTS = [4096, 8192, 16384, 32768, 65536, 131072]

/**
 * Per-load knobs for one checkpoint. Every option is forwarded verbatim; the backend
 * returns a decision receipt and the UI surfaces every adjustment after the swap.
 */
export function LoadOptions({ model, onDone }: { model: LocalModel; onDone: () => void }) {
  const telemetry = useStore(telemetryStore)
  const { t } = useI18n()
  const [budget, setBudget] = useState('')
  const [concurrency, setConcurrency] = useState('')
  const [context, setContext] = useState('auto')
  const [kvType, setKvType] = useState('auto')
  const [tiered, setTiered] = useState(false)
  const [tier0, setTier0] = useState('')
  const [ramBudget, setRamBudget] = useState('')
  const [sparse, setSparse] = useState('off')
  const [allowExt, setAllowExt] = useState(false)
  const [thinking, setThinking] = useState(model.thinking !== false)
  const [error, setError] = useState('')

  const ctx = telemetry.data?.context
  const native =
    model.max_context && model.max_context > 0
      ? model.max_context
      : (ctx?.model_native_max_seq_len ?? ctx?.model_max_context ?? 0)
  const serverConc = ctx?.max_concurrency ?? 0
  const vramCap = Math.round(telemetry.data?.memory?.vram_budget_mb ?? 0)
  const contextValues = Array.from(new Set([...CONTEXTS, ...(native > 0 ? [native] : [])])).sort((a, b) => a - b)
  const selected = context === 'auto' ? 0 : Number(context)
  const overNative = native > 0 && selected > native
  const sparseHint = tiered
    ? t('int8 conflicts with tiered KV')
    : kvType !== 'fp16'
      ? t('int8 needs FP16 KV')
      : t('int8 sets Radix off')
  const contextHint = selected === 0
    ? native > 0 ? t('auto · native {n}', { n: fmtTokens(native) }) : t('from VRAM budget')
    : overNative && allowExt ? t('YaRN ×{f}', { f: (selected / native).toFixed(2) }) : t('explicit window')

  const submit = (): void => {
    const okRange = (value: string, lo: number, hi: number): boolean => {
      if (value.length === 0) return true
      const n = Number(value)
      return Number.isFinite(n) && n >= lo && n <= hi
    }
    if (
      !okRange(concurrency, 1, 16) ||
      !okRange(budget, 0, 1048576) ||
      !okRange(tier0, 0, 1048576) ||
      !okRange(ramBudget, 0, 16777216)
    ) {
      setError(t('Check option ranges'))
      return
    }
    setError('')
    const knobs: Record<string, number | string | boolean> = {
      kv_type: kvType,
      kv_tiered: tiered,
      kv_sparse_offload: sparse,
    }
    if (budget.length > 0) knobs.vram_budget_mib = Number(budget)
    if (concurrency.length > 0) knobs.max_concurrency = Number(concurrency)
    if (context !== 'auto') knobs.max_seq_len = Number(context)
    if (tiered && tier0.length > 0) knobs.kv_tier0_blocks = Number(tier0)
    if ((tiered || sparse !== 'off') && ramBudget.length > 0) {
      knobs.ram_kv_budget_mb = Number(ramBudget)
    }
    if (allowExt) {
      knobs.allow_extended_context = true
      knobs.rope_scaling = 'yarn'
    }
    if (model.thinking !== false) knobs.thinking = thinking ? 'on' : 'off'
    void loadModel(model.path, knobs).then((ok) => {
      if (ok) onDone()
    })
  }

  return (
    <div
      className="loom-field-grid rounded-[var(--radius-md)] bg-[var(--bg-wash)] p-3"
      onKeyDown={(event) => {
        if (isImeComposing(event)) return
        if (event.key === 'Escape') {
          event.stopPropagation()
          onDone()
        } else if (event.key === 'Enter' && !(event.target instanceof HTMLButtonElement)) {
          event.preventDefault()
          submit()
        }
      }}
    >
      <Field label={t('VRAM budget')} hint={t('MiB · blank = safe cap')}>
        <TextInput
          autoFocus
          inputMode="numeric"
          placeholder={vramCap > 0 ? `auto · ${vramCap}` : 'auto'}
          value={budget}
          onChange={(event) => setBudget(event.target.value.replace(/[^0-9]/g, ''))}
        />
      </Field>
      <Field label={t('context')} hint={contextHint}>
        <Select value={context} onChange={(event) => setContext(event.target.value)}>
          <option value="auto">{t('Auto')}</option>
          {contextValues.map((v) => {
            const over = native > 0 && v > native
            const label = `${fmtTokens(v)}${v === native ? ` · ${t('native')}` : ''}${
              over && !allowExt ? ` (> ${fmtTokens(native)})` : ''
            }`
            return (
              <option key={v} value={String(v)} disabled={over && !allowExt}>
                {label}
              </option>
            )
          })}
        </Select>
      </Field>
      <Field label={t('max_concurrency')} hint={serverConc > 0 ? t('server {n}', { n: serverConc }) : '1–16'}>
        <TextInput
          inputMode="numeric"
          placeholder={serverConc > 0 ? String(serverConc) : '1–16'}
          value={concurrency}
          onChange={(event) => setConcurrency(event.target.value.replace(/[^0-9]/g, ''))}
        />
      </Field>
      <Field label={t('KV precision')}>
        <Select
          value={kvType}
          onChange={(event) => {
            const next = event.target.value
            setKvType(next)
            if (next !== 'fp16') setSparse('off')
          }}
        >
          <option value="auto">{t('Auto')}</option>
          <option
            value="q8_0"
            disabled={Boolean(telemetry.data?.backend) && telemetry.data?.backend !== 'cuda'}
          >
            Q8_0
          </option>
          <option value="fp16">FP16</option>
        </Select>
      </Field>
      <Field
        label={t('tiered KV')}
        hint={tiered ? (telemetry.data?.backend === 'cuda' ? t('HiRadix · VRAM/RAM/NVMe') : t('VRAM/RAM/NVMe')) : t('VRAM only')}
      >
        <label className="flex h-8 min-w-0 items-center gap-2 text-[11px] text-[var(--text-secondary)]">
          <input
            type="checkbox"
            checked={tiered}
            onChange={(event) => {
              const next = event.target.checked
              setTiered(next)
              if (next) setSparse('off')
            }}
            className="h-3.5 w-3.5 accent-[var(--chart-1)]"
          />
          <span className="truncate">{t('RAM / SSD spill')}</span>
        </label>
      </Field>
      {tiered ? (
        <Field label={t('tier0 blocks')} hint={t('blank = auto (~1/4)')}>
          <TextInput
            inputMode="numeric"
            value={tier0}
            onChange={(event) => setTier0(event.target.value.replace(/[^0-9]/g, ''))}
          />
        </Field>
      ) : null}
      {tiered || sparse !== 'off' ? (
        <Field label={t('ram budget')} hint={t('MiB · blank = 512')}>
          <TextInput
            inputMode="numeric"
            value={ramBudget}
            onChange={(event) => setRamBudget(event.target.value.replace(/[^0-9]/g, ''))}
          />
        </Field>
      ) : null}
      <Field label={t('kv_sparse_offload')} hint={sparseHint}>
        <Select
          value={sparse}
          onChange={(event) => setSparse(event.target.value)}
        >
          <option value="off">{t('off')}</option>
          <option value="int8" disabled={tiered || kvType !== 'fp16'}>
            int8
          </option>
        </Select>
      </Field>
      <Field label={t('extended context')} hint={native > 0 ? `${t('native')} ${fmtTokens(native)}` : t('YaRN opt-in')}>
        <label className="flex h-8 min-w-0 items-center gap-2 text-[11px] text-[var(--text-secondary)]">
          <input
            type="checkbox"
            checked={allowExt}
            onChange={(event) => {
              const next = event.target.checked
              setAllowExt(next)
              if (!next && overNative) setContext(native > 0 ? String(native) : 'auto')
            }}
            className="h-3.5 w-3.5 accent-[var(--chart-1)]"
          />
          <span className="truncate">{t('Allow > native')}</span>
        </label>
      </Field>
      <Field
        label={t('Thinking mode')}
        hint={model.thinking === false ? t('not a thinking model') : t('reason before replying')}
      >
        <label className="flex h-8 min-w-0 items-center gap-2 text-[11px] text-[var(--text-secondary)]">
          <input
            type="checkbox"
            checked={thinking}
            disabled={model.thinking === false}
            onChange={(event) => setThinking(event.target.checked)}
            className="h-3.5 w-3.5 accent-[var(--chart-1)]"
          />
          <span className="truncate">{t('Enable thinking')}</span>
        </label>
      </Field>
      {error ? (
        <p className="col-span-full text-[11px] text-[var(--error-text)]">{error}</p>
      ) : null}
      <div className="flex min-w-0 items-end">
        <Button
          variant="primary"
          className="w-full"
          aria-label={t('Load {id}', { id: model.id })}
          onClick={submit}
        >
          {t('Load model')}
        </Button>
      </div>
    </div>
  )
}
