import { Network, RefreshCw } from 'lucide-react'
import { useEffect, useState } from 'react'

import { ApiError, api } from '../../api/client'
import type { ClusterInfo } from '../../api/types'
import { CopyButton } from '../../components/CodeBlock'
import { Badge, Button, Card, SectionTitle } from '../../components/controls'
import { EmptyState } from '../../components/feedback'
import { absoluteUrl } from '../../api/hostBridge'
import { useStore } from '../../stores/createStore'
import { telemetryStore } from '../../stores/telemetry'
import { fmtBytes, fmtInt, fmtNum } from '../../lib/format'

function RecipeCard({ model }: { model: string }) {
  const host = new URL(absoluteUrl('/')).hostname
  const modelPath = model ? `models/${model}` : 'models/<model-dir>'
  const tail = `weft pp --role tail --model ${modelPath} --split auto --port 9100 --psk <shared-secret>`
  const head = `weft pp --role head --model ${modelPath} --split auto --peer ${host}:9100 --psk <shared-secret> --prompt "hello" --chat`

  return (
    <Card className="mx-auto mt-6 w-full max-w-[720px] p-4">
      <p className="mb-1 text-[13px] font-medium">Pair a second machine</p>
      <p className="mb-3 text-[12px] leading-relaxed text-[var(--text-secondary)]">
        This server is running single-node. Start a tail stage on the second machine, then a
        head stage here; the 5B-1 oracle picks the layer split from both profiles.
      </p>
      <div className="flex flex-col gap-2">
        {[{ label: '1 · tail (second machine)', command: tail }, { label: '2 · head (this machine)', command: head }].map(
          (step) => (
            <div key={step.label}>
              <div className="mb-1 flex items-center justify-between">
                <span className="text-[10px] uppercase tracking-wide text-[var(--text-tertiary)]">
                  {step.label}
                </span>
                <CopyButton text={step.command} label="copy" />
              </div>
              <code className="block overflow-x-auto rounded-[var(--radius-sm)] border border-[var(--border-subtle)] bg-[var(--bg-canvas)] px-2 py-1.5 font-mono text-[11px] text-[var(--text-secondary)]">
                {step.command}
              </code>
            </div>
          ),
        )}
      </div>
      <p className="mt-3 text-[10px] text-[var(--text-tertiary)]">
        Both nodes need the same checkpoint bytes and the same --psk. The console only renders what
        /v1/system/cluster reports.
      </p>
    </Card>
  )
}

function StageBox({ node }: { node: ClusterInfo['nodes'][number] }) {
  return (
    <Card className="min-w-0 flex-1 p-3">
      <div className="flex items-center justify-between">
        <span className="text-[10px] uppercase tracking-wide text-[var(--text-tertiary)]">
          {node.node_id}
        </span>
        <Badge tone="accent">{node.role}</Badge>
      </div>
      <p className="mt-1 text-[12px]">{node.backend}</p>
      <dl className="mt-2 grid grid-cols-2 gap-1 text-[10px] text-[var(--text-secondary)]">
        <dt className="text-[var(--text-tertiary)]">layers</dt>
        <dd className="tnum text-right">
          {node.stage_begin}–{node.stage_end}
        </dd>
        <dt className="text-[var(--text-tertiary)]">usable memory</dt>
        <dd className="tnum text-right">{fmtBytes(node.usable_memory_bytes)}</dd>
        <dt className="text-[var(--text-tertiary)]">vram budget</dt>
        <dd className="tnum text-right">{fmtBytes(node.vram_budget_bytes)}</dd>
        <dt className="text-[var(--text-tertiary)]">max concurrency</dt>
        <dd className="tnum text-right">{fmtInt(node.max_concurrency)}</dd>
      </dl>
    </Card>
  )
}

export function ClusterView() {
  const telemetry = useStore(telemetryStore)
  const [info, setInfo] = useState<ClusterInfo | null>(null)
  const [error, setError] = useState('')
  const [loading, setLoading] = useState(true)

  const load = (): void => {
    setLoading(true)
    api
      .cluster()
      .then((value) => {
        setInfo(value)
        setError('')
      })
      .catch((err: unknown) => {
        setError(err instanceof ApiError ? err.message : 'cluster endpoint unavailable')
        setInfo(null)
      })
      .finally(() => setLoading(false))
  }

  useEffect(load, [])

  return (
    <div className="scroll-y h-full p-4">
      <div className="mb-3 flex items-center justify-between">
        <SectionTitle>Cluster mesh</SectionTitle>
        <Button variant="secondary" onClick={load} icon={<RefreshCw size={12} strokeWidth={1.5} />}>
          {loading ? 'Refreshing…' : 'Refresh'}
        </Button>
      </div>

      {error ? <p className="mb-3 text-[11px] text-[var(--error)]">{error}</p> : null}

      {!info ? null : info.mode === 'single' ? (
        <EmptyState
          icon={<Network size={20} strokeWidth={1.5} />}
          title="Single node"
          body={`/v1/system/cluster reports one local stage${info.model ? ` serving ${info.model}` : ''}. No remote peer is connected, so no mesh is drawn.`}
          action={<RecipeCard model={info.model || telemetry.data?.model || ''} />}
        />
      ) : (
        <div className="flex flex-col gap-3">
          <div className="flex items-stretch gap-2">
            {info.nodes.slice(0, 1).map((node) => (
              <StageBox key={node.node_id} node={node} />
            ))}
            <div className="flex w-[150px] flex-none flex-col items-center justify-center rounded-[var(--radius-md)] border border-dashed border-[var(--border-strong)] px-2 py-3 text-[10px] text-[var(--text-secondary)]">
              <span className="uppercase tracking-wide text-[var(--text-tertiary)]">link</span>
              <span className="tnum mt-1">
                {info.link?.decode_rtt_ms != null ? `${fmtNum(info.link.decode_rtt_ms, 2)} ms` : '—'}
              </span>
              <span className="tnum">
                {info.link?.decode_bw_bytes_per_ms != null
                  ? `${fmtNum(info.link.decode_bw_bytes_per_ms)} B/ms`
                  : '—'}
              </span>
            </div>
            {info.nodes.slice(1).map((node) => (
              <StageBox key={node.node_id} node={node} />
            ))}
          </div>
          <p className="tnum text-[10px] text-[var(--text-tertiary)]">
            session_epoch {info.session_epoch ?? '—'} · model {info.model || '—'}
          </p>
        </div>
      )}
    </div>
  )
}
