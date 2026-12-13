import { Unplug } from 'lucide-react'
import { useState } from 'react'

import type { ClusterInfo, ClusterLink } from '../../api/types'
import { Badge, Button, Card, SectionTitle } from '../../components/controls'
import { fmtMb, fmtNum } from '../../lib/format'
import { disconnectCluster } from '../../stores/cluster'
import { LayerBar, type StageRange } from './LayerBar'

function Row({ label, value }: { label: string; value: string }) {
  return (
    <div className="flex items-baseline justify-between gap-2">
      <span className="shrink-0 text-[var(--text-tertiary)]">{label}</span>
      <span className="tnum min-w-0 truncate text-right text-[var(--text-secondary)]">{value}</span>
    </div>
  )
}

function StageCard({
  stage,
  role,
  device,
  begin,
  end,
  stepMs,
  memory,
  hasEmbed,
  hasLmHead,
  alive,
}: {
  stage: string
  role: string
  device: string
  begin: number
  end: number
  stepMs: number
  memory: string
  hasEmbed: boolean
  hasLmHead: boolean
  alive: boolean
}) {
  return (
    <Card className="min-w-0 flex-1 p-3">
      <div className="flex items-center justify-between gap-2">
        <span className="text-[10px] uppercase tracking-wide text-[var(--text-tertiary)]">
          {stage}
        </span>
        <Badge tone={alive ? 'exact' : 'approx'}>{role}</Badge>
      </div>
      <p className="mt-1 truncate text-[12px] text-[var(--text-primary)]" title={device}>
        {device || '—'}
      </p>
      <div className="mt-2 grid grid-cols-1 gap-0.5 text-[10px]">
        <Row label="layers" value={`${begin}–${end}`} />
        <Row label="step" value={stepMs > 0 ? `${fmtNum(stepMs, 2)} ms` : '—'} />
        <Row label="memory" value={memory} />
        <Row label="embed" value={hasEmbed ? 'yes' : 'no'} />
        <Row label="lm_head" value={hasLmHead ? 'yes' : 'no'} />
      </div>
    </Card>
  )
}

function LinkBridge({ link, alive }: { link: ClusterLink; alive: boolean }) {
  return (
    <div className="flex w-full min-w-0 flex-none flex-col justify-center rounded-[var(--radius-md)] border border-dashed border-[var(--border-strong)] px-2 py-2 lg:w-[200px]">
      <div className="mb-1 flex items-center justify-between gap-1">
        <span className="text-[10px] uppercase tracking-wide text-[var(--text-tertiary)]">
          PP link
        </span>
        <span
          className={`h-1.5 w-1.5 rounded-full ${alive ? 'bg-[var(--exact)]' : 'bg-[var(--approx)]'}`}
          title={alive ? 'tail alive' : 'tail unreachable'}
        />
      </div>
      <div className="grid grid-cols-1 gap-0.5 text-[10px]">
        <Row
          label="bw"
          value={link.bandwidth_mbps > 0 ? `${fmtNum(link.bandwidth_mbps, 1)} Mbps` : '—'}
        />
        <Row label="rtt p50" value={link.rtt_p50_ms > 0 ? `${fmtNum(link.rtt_p50_ms, 2)} ms` : '—'} />
        <Row label="rtt p95" value={link.rtt_p95_ms > 0 ? `${fmtNum(link.rtt_p95_ms, 2)} ms` : '—'} />
        <Row label="hmac" value={link.hmac_ms > 0 ? `${fmtNum(link.hmac_ms, 3)} ms` : '—'} />
        <div className="mt-1 flex items-center gap-1">
          <Badge tone={link.active_codec === 'int8' ? 'approx' : 'neutral'}>
            {link.active_codec || 'fp16'}
          </Badge>
          {link.int8_saved_ratio > 0 ? (
            <span className="tnum text-[10px] text-[var(--text-tertiary)]">
              saved {fmtNum(link.int8_saved_ratio * 100, 1)}%
            </span>
          ) : null}
        </div>
      </div>
    </div>
  )
}

export function ClusterTopology({ cluster }: { cluster: ClusterInfo }) {
  const [busy, setBusy] = useState(false)
  const local = cluster.local_node
  const peer = cluster.peer_node
  const degraded = cluster.mode === 'degraded_local'
  const epoch = cluster.session_epoch

  const ranges: StageRange[] = [
    {
      label: 'Head',
      begin: local.layer_begin,
      end: local.layer_end,
      stepMs: local.step_ms,
      hasEmbed: local.has_embed,
      hasLmHead: local.has_lm_head,
      color: 'var(--chart-1)',
      alive: true,
    },
  ]
  if (peer) {
    ranges.push({
      label: 'Tail',
      begin: peer.layer_begin,
      end: peer.layer_end,
      stepMs: peer.tail_step_ms,
      hasEmbed: peer.has_embed,
      hasLmHead: peer.has_lm_head,
      color: 'var(--chart-2)',
      alive: peer.alive,
    })
  }

  const drop = async (): Promise<void> => {
    setBusy(true)
    await disconnectCluster()
    setBusy(false)
  }

  return (
    <div className="flex flex-col gap-3">
      <div className="flex flex-wrap items-center justify-between gap-2">
        <div className="flex flex-wrap items-center gap-2">
          <Badge tone={degraded ? 'approx' : 'exact'} className="normal-case">
            {degraded ? `Degraded Local · Epoch ${epoch}` : `Hetero PP · Epoch ${epoch}`}
          </Badge>
          <span className="tnum text-[10px] text-[var(--text-tertiary)]">
            split {cluster.split} · {cluster.policy} · {cluster.wire_codec}
          </span>
        </div>
        <Button
          variant="danger"
          disabled={busy}
          onClick={() => void drop()}
          icon={<Unplug size={12} strokeWidth={1.5} />}
        >
          {busy ? 'Disconnecting…' : 'Disconnect'}
        </Button>
      </div>

      <div className="flex flex-col gap-2 lg:flex-row lg:items-stretch">
        <StageCard
          stage="Stage 0 · Head"
          role="head"
          device={`${local.device || local.backend} · this machine`}
          begin={local.layer_begin}
          end={local.layer_end}
          stepMs={local.step_ms}
          memory={fmtMb(local.vram_used_mb)}
          hasEmbed={local.has_embed}
          hasLmHead={local.has_lm_head}
          alive
        />
        <LinkBridge link={cluster.link} alive={peer?.alive ?? false} />
        <StageCard
          stage="Stage 1 · Tail"
          role={peer?.alive ? 'tail' : 'tail offline'}
          device={peer ? `${peer.device || peer.backend} · ${peer.host}:${peer.port}` : 'no peer attached'}
          begin={peer?.layer_begin ?? 0}
          end={peer?.layer_end ?? 0}
          stepMs={peer?.tail_step_ms ?? 0}
          memory={peer ? 'not reported' : '—'}
          hasEmbed={peer?.has_embed ?? false}
          hasLmHead={peer?.has_lm_head ?? false}
          alive={peer?.alive ?? false}
        />
      </div>

      <Card className="p-3">
        <SectionTitle right={<Badge>{cluster.model || '—'}</Badge>}>Pipeline layers</SectionTitle>
        <LayerBar total={local.total_layers} stages={ranges} />
      </Card>

      <div className="tnum flex flex-wrap items-center gap-x-3 gap-y-1 text-[10px] text-[var(--text-tertiary)]">
        <span>session_epoch {epoch}</span>
        <span>split {cluster.split}</span>
        <span>policy {cluster.policy}</span>
        <span>wire_codec {cluster.wire_codec}</span>
        <span>model_dir {cluster.model_dir || '—'}</span>
      </div>
    </div>
  )
}
