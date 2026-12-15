import { isImeComposing } from '../../lib/ime'
import { useState } from 'react'

import type { LocalModel } from '../../api/types'
import { Button, Field, Select, TextInput } from '../../components/controls'
import { useI18n } from '../../i18n'
import { useStore } from '../../stores/createStore'
import { loadModel } from '../../stores/catalog'
import { telemetryStore } from '../../stores/telemetry'

/** `max_seq_len` choices; `auto` lets the server size the window from VRAM. */
const CONTEXTS: Array<{ label: string; value: string }> = [
  { label: 'Auto', value: 'auto' },
  { label: '4K', value: '4096' },
  { label: '8K', value: '8192' },
  { label: '16K', value: '16384' },
  { label: '32K', value: '32768' },
  { label: '64K', value: '65536' },
]

/**
 * Load knob row for one checkpoint: VRAM budget, concurrency, context window and the
 * tiered-KV controls that hold a long context without OOM.
 */
export function LoadOptions({ model, onDone }: { model: LocalModel; onDone: () => void }) {
  const telemetry = useStore(telemetryStore)
  const { t } = useI18n()
  const [budget, setBudget] = useState('')
  const [concurrency, setConcurrency] = useState('4')
  const [context, setContext] = useState('auto')
  const [tiered, setTiered] = useState(false)
  const [tier0, setTier0] = useState('')
  const [ramBudget, setRamBudget] = useState('')
  const [sparse, setSparse] = useState('off')

  const submit = (): void => {
    const knobs: Record<string, number | string | boolean> = {}
    if (budget.length > 0) knobs.vram_budget_mib = Number(budget)
    if (concurrency.length > 0) knobs.max_concurrency = Number(concurrency)
    if (context !== 'auto') knobs.max_seq_len = Number(context)
    if (sparse !== 'off') knobs.kv_sparse_offload = sparse
    if (tiered) {
      knobs.kv_tiered = true
      if (tier0.length > 0) knobs.kv_tier0_blocks = Number(tier0)
      if (ramBudget.length > 0) knobs.ram_kv_budget_mb = Number(ramBudget)
    }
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
      <Field label={t('VRAM budget')} hint={t('MiB, blank = auto')}>
        <TextInput
          autoFocus
          inputMode="numeric"
          placeholder={String(Math.round(telemetry.data?.memory?.vram_budget_mb ?? 0) || 'auto')}
          value={budget}
          onChange={(event) => setBudget(event.target.value.replace(/[^0-9]/g, ''))}
        />
      </Field>
      <Field label={t('context')} hint={context === 'auto' ? t('from VRAM budget') : t('explicit window')}>
        <Select value={context} onChange={(event) => setContext(event.target.value)}>
          {CONTEXTS.map((c) => (
            <option key={c.value} value={c.value}>
              {c.value === 'auto' ? t('Auto') : c.label}
            </option>
          ))}
        </Select>
      </Field>
      <Field label={t('max_concurrency')}>
        <TextInput
          inputMode="numeric"
          value={concurrency}
          onChange={(event) => setConcurrency(event.target.value.replace(/[^0-9]/g, ''))}
        />
      </Field>
      <Field label={t('tiered KV')} hint={tiered ? t('Disables Radix prefix cache') : t('VRAM only')}>
        <label className="flex h-8 min-w-0 items-center gap-2 text-[11px] text-[var(--text-secondary)]">
          <input
            type="checkbox"
            checked={tiered}
            onChange={(event) => setTiered(event.target.checked)}
            className="h-3.5 w-3.5 accent-[var(--chart-1)]"
          />
          <span className="truncate">{t('RAM / SSD spill')}</span>
        </label>
      </Field>
      {tiered ? (
        <>
          <Field label={t('tier0 blocks')} hint={t('blank = auto quarter')}>
            <TextInput
              inputMode="numeric"
              value={tier0}
              onChange={(event) => setTier0(event.target.value.replace(/[^0-9]/g, ''))}
            />
          </Field>
          <Field label={t('ram budget')} hint="MiB">
            <TextInput
              inputMode="numeric"
              value={ramBudget}
              onChange={(event) => setRamBudget(event.target.value.replace(/[^0-9]/g, ''))}
            />
          </Field>
        </>
      ) : null}
      <Field label={t('kv_sparse_offload')}>
        <Select value={sparse} onChange={(event) => setSparse(event.target.value)}>
          <option value="off">{t('off')}</option>
          <option value="auto">{t('auto')}</option>
          <option value="topk">topk</option>
        </Select>
      </Field>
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
