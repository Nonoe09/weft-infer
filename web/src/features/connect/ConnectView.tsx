import { CheckCircle2, PlugZap, XCircle } from 'lucide-react'
import { useMemo, useState } from 'react'

import { ApiError, api } from '../../api/client'
import type { ChatRequest, Priority } from '../../api/types'
import { CopyButton } from '../../components/CodeBlock'
import { Badge, Button, Card, Field, SectionTitle, Select } from '../../components/controls'
import { absoluteUrl } from '../../api/hostBridge'
import { useStore } from '../../stores/createStore'
import { telemetryStore } from '../../stores/telemetry'
import { fmtNum } from '../../lib/format'

interface Tool {
  id: string
  name: string
  endpoint: string
  note: string
}

const TOOLS: Tool[] = [
  { id: 'claude', name: 'Claude Code', endpoint: '/v1/messages', note: 'ANTHROPIC_BASE_URL' },
  { id: 'codex', name: 'Codex CLI', endpoint: '/v1/responses', note: 'OpenAI Responses API' },
  { id: 'cursor', name: 'Cursor / Cline', endpoint: '/v1/chat/completions', note: 'OpenAI-compatible base URL' },
  { id: 'curl', name: 'cURL', endpoint: '/v1/chat/completions', note: 'three protocols' },
]

function body(model: string, priority: Priority): ChatRequest {
  return {
    model,
    messages: [{ role: 'user', content: 'ping' }],
    stream: false,
    max_tokens: 1,
    temperature: 0,
    top_p: 1,
    priority,
  }
}

function snippet(
  tool: Tool,
  origin: string,
  model: string,
  priority: Priority,
  authRequired: boolean,
): string {
  const payload = JSON.stringify(body(model, priority))
  if (tool.id === 'claude') {
    return `export ANTHROPIC_BASE_URL=${origin}
export ANTHROPIC_AUTH_TOKEN=weft
claude -p "hello"

# raw
curl -s ${origin}/v1/messages \\
  -H 'content-type: application/json' \\
  -d '{"model":"${model}","max_tokens":64,"messages":[{"role":"user","content":"hi"}]}'`
  }
  if (tool.id === 'codex') {
    return `export OPENAI_BASE_URL=${origin}/v1
export OPENAI_API_KEY=weft

curl -s ${origin}/v1/responses \\
  -H 'content-type: application/json' \\
  -d '{"model":"${model}","input":"hi","max_output_tokens":64}'`
  }
  if (tool.id === 'curl') {
    return `# chat (OpenAI)
curl -s ${origin}/v1/chat/completions -H 'content-type: application/json' -d '${payload}'

# anthropic
curl -s ${origin}/v1/messages -H 'content-type: application/json' \\
  -d '{"model":"${model}","max_tokens":16,"messages":[{"role":"user","content":"hi"}]}'

# responses
curl -s ${origin}/v1/responses -H 'content-type: application/json' \\
  -d '{"model":"${model}","input":"hi","max_output_tokens":16}'`
  }
  return `base_url = ${origin}/v1
api_key  = ${authRequired ? '$WEFT_API_KEY' : 'weft'}
model    = ${model}

curl -s ${origin}${tool.endpoint} \\
  -H 'content-type: application/json' \\
  -d '${payload}'`
}

export function ConnectView() {
  const telemetry = useStore(telemetryStore)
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
      const response = await api.probe(tool.endpoint, body(model, priority))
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
          <p className="mb-2 rounded-[var(--radius-sm)] border border-[var(--border-strong)] px-2 py-1.5 text-[11px] text-[var(--text-secondary)]">
            This server requires an API key on <span className="font-mono">/v1/*</span>. Send it as{' '}
            <span className="font-mono">Authorization: Bearer $WEFT_API_KEY</span> or{' '}
            <span className="font-mono">x-api-key</span>.
          </p>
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
