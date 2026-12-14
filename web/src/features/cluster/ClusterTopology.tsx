import { Unplug } from 'lucide-react'
import { useState } from 'react'

import type { ClusterInfo, ClusterLink } from '../../api/types'
import { Badge, Button, Card, SectionTitle } from '../../components/controls'
import { useI18n } from '../../i18n'
import { fmtMb, fmtNum } from '../../lib/format'
import { disconnectCluster } from '../../stores/cluster'
import { LayerBar, type StageRange } from './LayerBar'

function Row({ label, value }: { label: string; value: string }) {
  return (
    <div className="flex min-w-0 items-baseline justify-between gap-2">
      <span className="shrink-0 text-[var(--text-tertiary)]">{label}</span>
      <span className="tnum min-w-0 truncate text-right text-[var(--text-secondary)]" title={value}>
        {value}
      </span>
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
  const { t } = useI18n()
  return (
    <Card className="min-w-0 p-3 sm:p-4">
      <div className="flex min-w-0 items-center justify-between gap-2">
        <span className="min-w-0 truncate text-[11px] text-[var(--text-tertiary)]">{stage}</span>
        <Badge tone={alive ? 'exact' : 'approx'}>{role}</Badge>
      </div>
      <p className="mt-1.5 truncate text-[12px] font-medium text-[var(--text-primary)]" title={device}>
        {device || '—'}
      </p>
      <div className="mt-2.5 grid grid-cols-1 gap-1 text-[10px]">
        <Row label={t('layers')} value={`${begin}–${end}`} />
        <Row label={t('step')} value={stepMs > 0 ? `${fmtNum(stepMs, 2)} ms` : '—'} />
        <Row label={t('memory')} value={memory} />
        <Row label="embed" value={hasEmbed ? t('yes') : t('no')} />
        <Row label="lm_head" value={hasLmHead ? t('yes') : t('no')} />
      </div>
    </Card>
  )
}

function LinkBridge({ link, alive }: { link: ClusterLink; alive: boolean }) {
  const { t } = useI18n()
  return (
    <div className="flex min-w-0 flex-col justify-center rounded-[var(--radius-md)] bg-[var(--bg-wash)] px-3 py-3">
      <div className="mb-1.5 flex items-center justify-between gap-1">
        <span className="text-[11px] text-[var(--text-tertiary)]">{t('PP link')}</span>
        <span
          className={`h-1.5 w-1.5 rounded-full ${alive ? 'bg-[var(--exact)]' : 'bg-[var(--approx)]'}`}
          title={alive ? t('tail alive') : t('tail unreachable')}
        />
      </div>
      <div className="grid grid-cols-1 gap-1 text-[10px]">
        <Row
          label={t('bw')}
          value={link.bandwidth_mbps > 0 ? `${fmtNum(link.bandwidth_mbps, 1)} Mbps` : '—'}
        />
        <Row
          label={t('rtt p50')}
          value={link.rtt_p50_ms > 0 ? `${fmtNum(link.rtt_p50_ms, 2)} ms` : '—'}
        />
        <Row
          label={t('rtt p95')}
          value={link.rtt_p95_ms > 0 ? `${fmtNum(link.rtt_p95_ms, 2)} ms` : '—'}
        />
        <Row label={t('hmac')} value={link.hmac_ms > 0 ? `${fmtNum(link.hmac_ms, 3)} ms` : '—'} />
        <div className="mt-1 flex min-w-0 flex-wrap items-center gap-1.5">
          <Badge tone={link.active_codec === 'int8' ? 'approx' : 'neutral'}>
            {link.active_codec || 'fp16'}
          </Badge>
          {link.int8_saved_ratio > 0 ? (
            <span className="tnum text-[10px] text-[var(--text-tertiary)]">
              {t('saved {n}%', { n: fmtNum(link.int8_saved_ratio * 100, 1) })}
            </span>
          ) : null}
        </div>
      </div>
    </div>
  )
}

export function ClusterTopology({ cluster }: { cluster: ClusterInfo }) {
  const { t } = useI18n()
  const [busy, setBusy] = useState(false)
  const local = cluster.local_node
  const peer = cluster.peer_node
  const degraded = cluster.mode === 'degraded_local'
  const epoch = cluster.session_epoch

  const ranges: StageRange[] = [
    {
      label: t('Head'),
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
      label: t('Tail'),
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
    <div className="flex min-w-0 flex-col gap-3">
      <div className="flex min-w-0 flex-wrap items-center justify-between gap-2">
        <div className="flex min-w-0 flex-wrap items-center gap-2">
          <Badge tone={degraded ? 'approx' : 'exact'}>
            {t(degraded ? 'Degraded Local · Epoch {n}' : 'Hetero PP · Epoch {n}', { n: epoch })}
          </Badge>
          <span className="tnum text-[10px] text-[var(--text-tertiary)]">
            {t('split {n} · {policy} · {codec}', {
              n: cluster.split,
              policy: t(cluster.policy === 'capacity' ? 'capacity' : 'balanced'),
              codec: cluster.wire_codec === 'auto' ? t('auto') : cluster.wire_codec,
            })}
          </span>
        </div>
        <Button
          variant="danger"
          disabled={busy}
          onClick={() => void drop()}
          icon={<Unplug size={12} strokeWidth={1.5} />}
        >
          {busy ? t('Disconnecting…') : t('Disconnect')}
        </Button>
      </div>

      <div className="loom-stage-row">
        <StageCard
          stage={t('Stage 0 · Head')}
          role={t('head')}
          device={`${local.device || local.backend} · ${t('this machine')}`}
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
          stage={t('Stage 1 · Tail')}
          role={peer?.alive ? t('tail') : t('tail offline')}
          device={
            peer
              ? `${peer.device || peer.backend} · ${peer.host}:${peer.port}`
              : t('no peer attached')
          }
          begin={peer?.layer_begin ?? 0}
          end={peer?.layer_end ?? 0}
          stepMs={peer?.tail_step_ms ?? 0}
          memory={peer ? t('not reported') : '—'}
          hasEmbed={peer?.has_embed ?? false}
          hasLmHead={peer?.has_lm_head ?? false}
          alive={peer?.alive ?? false}
        />
      </div>

      <Card className="min-w-0 p-3 sm:p-4">
        <SectionTitle right={<Badge>{cluster.model || '—'}</Badge>}>{t('Pipeline layers')}</SectionTitle>
        <LayerBar total={local.total_layers} stages={ranges} />
      </Card>

      <div className="tnum flex min-w-0 flex-wrap items-center gap-x-3 gap-y-1 text-[10px] text-[var(--text-tertiary)]">
        <span>{t('session_epoch')} {epoch}</span>
        <span>{t('split')} {cluster.split}</span>
        <span>{t('policy')} {t(cluster.policy === 'capacity' ? 'capacity' : 'balanced')}</span>
        <span>{t('wire_codec')} {cluster.wire_codec === 'auto' ? t('auto') : cluster.wire_codec}</span>
        <span className="min-w-0 max-w-full truncate" title={cluster.model_dir}>
          {t('model_dir')} {cluster.model_dir || '—'}
        </span>
      </div>
    </div>
  )
}
