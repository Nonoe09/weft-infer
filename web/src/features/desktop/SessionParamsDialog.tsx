// Session inference settings. These are written to SQLite and read by the Rust agent for
// every model call (system prompt, temperature, max_tokens, max ReAct steps).

import { useEffect, useState } from 'react'

import { Button, Field, Select, TextInput } from '../../components/controls'
import { useI18n } from '../../i18n'
import { Modal } from '../../components/Modal'
import { useStore } from '../../stores/createStore'
import type { ThinkingMode } from '../../api/desktop'
import { desktopStore, updateActiveSession } from '../../stores/desktop'

interface Params {
  temperature?: number
  max_tokens?: number
  max_steps?: number
}

function parseParams(raw: string): Params {
  try {
    return JSON.parse(raw) as Params
  } catch {
    return {}
  }
}

function clamp(value: number, min: number, max: number, fallback: number): number {
  if (!Number.isFinite(value)) return fallback
  return Math.min(max, Math.max(min, value))
}

export function SessionParamsDialog({ open, onClose }: { open: boolean; onClose: () => void }) {
  const { session } = useStore(desktopStore)
  const { t } = useI18n()
  const [model, setModel] = useState('')
  const [system, setSystem] = useState('')
  const [temperature, setTemperature] = useState('0.2')
  const [maxTokens, setMaxTokens] = useState('4096')
  const [maxSteps, setMaxSteps] = useState('16')
  const [thinking, setThinking] = useState<ThinkingMode>('auto')
  const [busy, setBusy] = useState(false)

  useEffect(() => {
    if (!open || !session) return
    const parsed = parseParams(session.params_json)
    setModel(session.model)
    setSystem(session.system_prompt)
    setTemperature(String(parsed.temperature ?? 0.2))
    setMaxTokens(String(parsed.max_tokens ?? 4096))
    setMaxSteps(String(parsed.max_steps ?? 16))
    setThinking(session.thinking_mode ?? 'auto')
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [open, session?.id])

  if (!session) return null

  const save = async (): Promise<void> => {
    setBusy(true)
    const next: Params = {
      ...parseParams(session.params_json),
      temperature: clamp(Number(temperature), 0, 2, 0.2),
      max_tokens: Math.round(clamp(Number(maxTokens), 64, 32_768, 4096)),
      max_steps: Math.round(clamp(Number(maxSteps), 1, 64, 16)),
    }
    await updateActiveSession({
      model: model.trim(),
      system_prompt: system,
      params_json: JSON.stringify(next),
      thinking_mode: thinking,
    })
    setBusy(false)
    onClose()
  }

  return (
    <Modal
      open={open}
      title={t('Session parameters')}
      onClose={onClose}
      width={560}
      footer={
        <>
          <Button variant="ghost" onClick={onClose}>
            {t('Cancel')}
          </Button>
          <Button variant="primary" disabled={busy} onClick={() => void save()}>
            {t('Save')}
          </Button>
        </>
      }
    >
      <div className="space-y-3">
        <Field label={t('Model')} hint={t('must match /v1/models')}>
          <TextInput
            value={model}
            placeholder={t('leave blank to use the first loaded model')}
            onChange={(event) => setModel(event.target.value)}
          />
        </Field>
        <Field label={t('System prompt')} hint={t('blank uses the built-in engineering prompt')}>
          <textarea
            value={system}
            rows={4}
            onChange={(event) => setSystem(event.target.value)}
            className="scroll-y w-full resize-y rounded-[var(--radius-sm)] border border-[var(--border-subtle)] bg-[var(--bg-elevated)] px-2 py-1.5 font-mono text-[11px] leading-relaxed text-[var(--text-primary)] outline-none focus:border-[var(--border-strong)]"
          />
        </Field>
        <div className="grid grid-cols-1 gap-2 sm:grid-cols-3">
          <Field label={t('Temperature')} hint="0–2">
            <TextInput
              type="number"
              step="0.05"
              min="0"
              max="2"
              value={temperature}
              onChange={(event) => setTemperature(event.target.value)}
            />
          </Field>
          <Field label={t('Max tokens')} hint="64–32768">
            <TextInput
              type="number"
              step="64"
              min="64"
              max="32768"
              value={maxTokens}
              onChange={(event) => setMaxTokens(event.target.value)}
            />
          </Field>
          <Field label={t('Max steps')} hint="1–64">
            <TextInput
              type="number"
              step="1"
              min="1"
              max="64"
              value={maxSteps}
              onChange={(event) => setMaxSteps(event.target.value)}
            />
          </Field>
        </div>
        <Field label={t('Thinking mode')}>
          <Select value={thinking} onChange={(event) => setThinking(event.target.value as ThinkingMode)}>
            <option value="auto">{t('Auto — follow the model default')}</option>
            <option value="on">{t('Think — enable reasoning')}</option>
            <option value="off">{t('Direct — disable reasoning')}</option>
          </Select>
        </Field>
        <p className="text-[10px] leading-relaxed text-[var(--text-tertiary)]">{t('The reply budget is additionally capped by the model advertised context window, so an 8K model automatically gets a smaller reply instead of a 400.')}</p>
      </div>
    </Modal>
  )
}
