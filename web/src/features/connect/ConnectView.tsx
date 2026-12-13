import { CheckCircle2, KeyRound, PlugZap, XCircle } from 'lucide-react'
import { useMemo, useState } from 'react'

import { ApiError, api } from '../../api/client'
import type { Priority } from '../../api/types'
import { CopyButton } from '../../components/CodeBlock'
import { Badge, Button, Card, Field, SectionTitle, Select } from '../../components/controls'
import { absoluteUrl } from '../../api/hostBridge'
import { useStore } from '../../stores/createStore'
import { authStore, openAuth } from '../../stores/auth'
import { telemetryStore } from '../../stores/telemetry'
import { fmtNum } from '../../lib/format'
import { KEY_PLACEHOLDER, TOOLS, probeBody, snippet } from './snippets'

export function ConnectView() {
  const telemetry = useStore(telemetryStore)
  const auth = useStore(authStore)
  const [selected, setSelected] = useState('claude')
  const [priority, setPriority] = useState<Priority>('agent')
  const [result, setResult] = useState<{ ok: boolean; status: number; latencyMs: number; fidelity: string; detail: string } | null>(null)
  const [probing, setProbing] = useState(false)

  const origin = useMemo(() => absoluteUrl('/').replace(/\/$/, ''), [])
  const model = telemetry.data?.model || 'Qwen2.5-7B-Instruct-AWQ'
  const authRequired = telemetry.data?.auth_required === true
  const tool = TOOLS.find((entry) => entry.id === selected) ?? TOOLS[0]!

  const probe = async (): Promise<void> => {
    setProbing(true)
    setResult(null)
    try {
      const response = await api.probe(tool.endpoint, probeBody(model, priority))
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
        detail: err instanceof ApiError ? err.message : 'network error',
      })
    } finally {
      setProbing(false)
    }
  }

  return (
    <div className="flex h-full min-h-0">
      <div className="flex w-[220px] flex-none flex-col border-r border-[var(--border-subtle)] bg-[var(--bg-surface)] p-2">
        <SectionTitle>Tools</SectionTitle>
        {TOOLS.map((entry) => (
          <button
            key={entry.id}
            type="button"
            onClick={() => {
              setSelected(entry.id)
              setResult(null)
            }}
            className={`flex flex-col rounded-[var(--radius-sm)] px-2 py-1.5 text-left ${
              selected === entry.id
                ? 'bg-[var(--bg-elevated)] text-[var(--text-primary)]'
                : 'text-[var(--text-secondary)] hover:bg-[var(--bg-hover)]'
            }`}
          >
            <span className="text-[12px]">{entry.name}</span>
            <span className="truncate font-mono text-[10px] text-[var(--text-tertiary)]">
              {entry.endpoint}
            </span>
          </button>
        ))}
      </div>

      <div className="scroll-y min-w-0 flex-1 p-4">
        <div className="mb-3 flex items-start justify-between gap-3">
          <div>
            <h1 className="text-[15px] font-medium">{tool.name}</h1>
            <p className="text-[12px] text-[var(--text-tertiary)]">{tool.note}</p>
          </div>
          <Badge tone="accent">{tool.endpoint}</Badge>
        </div>

        <div className="mb-3 grid grid-cols-1 gap-2 md:grid-cols-3">
          <Field label="origin">
            <code className="flex h-7 items-center overflow-x-auto rounded-[var(--radius-sm)] border border-[var(--border-subtle)] bg-[var(--bg-elevated)] px-2 font-mono text-[11px]">
              {origin}
            </code>
          </Field>
          <Field label="model">
            <code className="flex h-7 items-center overflow-x-auto rounded-[var(--radius-sm)] border border-[var(--border-subtle)] bg-[var(--bg-elevated)] px-2 font-mono text-[11px]">
              {model}
            </code>
          </Field>
          <Field label="priority">
            <Select value={priority} onChange={(event) => setPriority(event.target.value as Priority)}>
              <option value="interactive">interactive</option>
              <option value="agent">agent</option>
              <option value="background">background</option>
            </Select>
          </Field>
        </div>

        {authRequired ? (
          <div className="mb-2 flex flex-wrap items-center gap-2 rounded-[var(--radius-sm)] border border-[var(--border-strong)] px-2 py-1.5 text-[11px] text-[var(--text-secondary)]">
            <span>
              This server requires a key on <span className="font-mono">/v1/*</span>: send
              {' '}
              <span className="font-mono">Authorization: Bearer {KEY_PLACEHOLDER}</span> or{' '}
              <span className="font-mono">x-api-key: {KEY_PLACEHOLDER}</span>.
            </span>
            <Button
              variant="secondary"
              onClick={openAuth}
              icon={<KeyRound size={11} strokeWidth={1.5} />}
            >
              {auth.hasKey ? 'Replace key' : 'Enter key'}
            </Button>
          </div>
        ) : null}

        <Card className="p-3">
          <div className="mb-1 flex items-center justify-between">
            <SectionTitle>Setup</SectionTitle>
            <CopyButton text={snippet(tool, origin, model, priority, authRequired)} label="copy all" />
          </div>
          <pre className="scroll-y max-h-[320px] whitespace-pre-wrap rounded-[var(--radius-sm)] border border-[var(--border-subtle)] bg-[var(--bg-canvas)] p-2 font-mono text-[11px] leading-relaxed text-[var(--text-secondary)]">
            {snippet(tool, origin, model, priority, authRequired)}
          </pre>
        </Card>

        <div className="mt-3 flex items-center gap-2">
          <Button
            variant="primary"
            disabled={probing}
            onClick={() => void probe()}
            icon={<PlugZap size={12} strokeWidth={1.5} />}
          >
            {probing ? 'Testing…' : 'Test connection'}
          </Button>
          {result ? (
            <span className="flex items-center gap-2 text-[11px]">
              {result.ok ? (
                <CheckCircle2 size={13} strokeWidth={1.5} className="text-[var(--exact)]" />
              ) : (
                <XCircle size={13} strokeWidth={1.5} className="text-[var(--error)]" />
              )}
              <span className="tnum">HTTP {result.status}</span>
              <span className="tnum">{fmtNum(result.latencyMs)} ms</span>
              {result.fidelity ? <Badge tone={result.fidelity === 'approx' ? 'approx' : 'exact'}>{result.fidelity}</Badge> : null}
            </span>
          ) : null}
        </div>

        {result ? (
          <pre className="scroll-y mt-2 max-h-[200px] whitespace-pre-wrap rounded-[var(--radius-sm)] border border-[var(--border-subtle)] bg-[var(--bg-canvas)] p-2 font-mono text-[10px] text-[var(--text-tertiary)]">
            {result.detail || '(empty body)'}
          </pre>
        ) : null}
      </div>
    </div>
  )
}
