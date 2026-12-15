import { CheckCircle2, KeyRound, PlugZap, XCircle } from 'lucide-react'
import { useMemo, useState } from 'react'

import { ApiError, api } from '../../api/client'
import type { Priority } from '../../api/types'
import { CodeBlock } from '../../components/CodeBlock'
import { Badge, Button, Card, Field, SectionTitle, Select } from '../../components/controls'
import { absoluteUrl } from '../../api/hostBridge'
import { useI18n } from '../../i18n'
import { useStore } from '../../stores/createStore'
import { authStore, openAuth } from '../../stores/auth'
import { telemetryStore } from '../../stores/telemetry'
import { fmtNum } from '../../lib/format'
import { KEY_PLACEHOLDER, TOOLS, probeBody, snippet } from './snippets'

export function ConnectView() {
  const telemetry = useStore(telemetryStore)
  const auth = useStore(authStore)
  const { t } = useI18n()
  const [selected, setSelected] = useState('claude')
  const [priority, setPriority] = useState<Priority>('agent')
  const [result, setResult] = useState<{ ok: boolean; status: number; latencyMs: number; fidelity: string; detail: string } | null>(null)
  const [probing, setProbing] = useState(false)

  const origin = useMemo(() => absoluteUrl('/').replace(/\/$/, ''), [])
  const model = telemetry.data?.model || 'Qwen2.5-7B-Instruct-AWQ'
  const authRequired = telemetry.data?.auth_required === true
  const tool = TOOLS.find((entry) => entry.id === selected) ?? TOOLS[0]!
  const setup = snippet(tool, origin, model, priority, authRequired)

  const probe = async (): Promise<void> => {
    setProbing(true)
    setResult(null)
    try {
      const response = await api.probe(tool.endpoint, probeBody(tool, model, priority))
      setResult({
        ok: response.ok,
        status: response.status,
        latencyMs: response.latencyMs,
        fidelity: response.fidelity,
        detail: response.body,
      })
    } catch (err) {
      setResult({
        ok: false,
        status: 0,
        latencyMs: 0,
        fidelity: '',
        detail: err instanceof ApiError ? err.message : t('network error'),
      })
    } finally {
      setProbing(false)
    }
  }

  return (
    <div className="loom-page" data-view="connect">
      <div className="loom-page-head">
        <div className="min-w-0">
          <h1 className="text-[15px] font-semibold tracking-[-0.01em] text-[var(--text-primary)]">
            {tool.name}
          </h1>
          <p className="mt-0.5 text-[12px] text-[var(--text-tertiary)]">{t(tool.note as 'three protocols')}</p>
        </div>
        <Badge tone="accent" className="max-w-full truncate">{tool.endpoint}</Badge>
      </div>

      <div className="loom-tool-grid">
        {TOOLS.map((entry) => (
          <button
            key={entry.id}
            type="button"
            onClick={() => {
              setSelected(entry.id)
              setResult(null)
            }}
            aria-pressed={selected === entry.id}
            className={`flex min-w-0 flex-col items-start rounded-[var(--radius-md)] px-3 py-2.5 text-left transition-colors ${
              selected === entry.id
                ? 'bg-[var(--accent-wash)] text-[var(--text-primary)]'
                : 'bg-[var(--bg-surface)] text-[var(--text-secondary)] hover:bg-[var(--bg-hover)]'
            }`}
          >
            <span className="max-w-full truncate text-[12px] font-medium">{entry.name}</span>
            <span className="max-w-full truncate font-mono text-[10px] text-[var(--text-tertiary)]">
              {entry.endpoint}
            </span>
          </button>
        ))}
      </div>

      <Card className="min-w-0 p-3 sm:p-4">
        <SectionTitle>{t('Setup')}</SectionTitle>
        <div className="loom-field-grid">
          <Field label={t('origin')}>
            <code className="flex h-8 min-w-0 items-center overflow-x-auto rounded-[var(--radius-sm)] bg-[var(--bg-wash)] px-2.5 font-mono text-[11px]">
              {origin}
            </code>
          </Field>
          <Field label={t('model')}>
            <code className="flex h-8 min-w-0 items-center overflow-x-auto rounded-[var(--radius-sm)] bg-[var(--bg-wash)] px-2.5 font-mono text-[11px]">
              {model}
            </code>
          </Field>
          <Field label={t('priority')}>
            <Select value={priority} onChange={(event) => setPriority(event.target.value as Priority)}>
              <option value="interactive">{t('interactive')}</option>
              <option value="agent">{t('agent')}</option>
              <option value="background">{t('background')}</option>
            </Select>
          </Field>
        </div>

        {authRequired ? (
          <div className="mt-3 flex min-w-0 flex-wrap items-center gap-2 rounded-[var(--radius-md)] bg-[var(--amber-wash)] px-3 py-2 text-[11px] text-[var(--text-secondary)]">
            <span className="min-w-0 flex-1 break-words">
              {t('This server requires a key on')}{' '}
              <span className="font-mono">/v1/*</span>
              {t(': send')} <span className="font-mono">Authorization: Bearer {KEY_PLACEHOLDER}</span>{' '}
              {t('or')} <span className="font-mono">x-api-key: {KEY_PLACEHOLDER}</span>.
            </span>
            <Button
              variant="secondary"
              onClick={openAuth}
              icon={<KeyRound size={11} strokeWidth={1.5} />}
            >
              {auth.hasKey ? t('Replace key') : t('Enter key')}
            </Button>
          </div>
        ) : null}

        <div className="mt-3 min-w-0">
          <CodeBlock language="bash" code={setup} />
        </div>

        <div className="mt-3 flex min-w-0 flex-wrap items-center gap-2">
          <Button
            variant="primary"
            disabled={probing}
            onClick={() => void probe()}
            icon={<PlugZap size={12} strokeWidth={1.5} />}
          >
            {probing ? t('Testing…') : t('Test connection')}
          </Button>
          {result ? (
            <span className="flex min-w-0 flex-wrap items-center gap-2 text-[11px]">
              {result.ok ? (
                <CheckCircle2 size={13} strokeWidth={1.5} className="text-[var(--exact)]" />
              ) : (
                <XCircle size={13} strokeWidth={1.5} className="text-[var(--error)]" />
              )}
              <span className="tnum">HTTP {result.status}</span>
              <span className="tnum">{fmtNum(result.latencyMs)} ms</span>
              {result.fidelity ? (
                <Badge tone={result.fidelity === 'approx' ? 'approx' : 'exact'}>
                  {t(result.fidelity === 'approx' ? 'approx' : 'exact')}
                </Badge>
              ) : null}
            </span>
          ) : null}
        </div>

        {result ? (
          <pre className="scroll-y mt-3 max-h-[200px] rounded-[var(--radius-md)] bg-[var(--bg-wash)] p-3 font-mono text-[10px] whitespace-pre-wrap break-all text-[var(--text-tertiary)]">
            {result.detail || t('(empty body)')}
          </pre>
        ) : null}
      </Card>
    </div>
  )
}
