import { Activity } from 'lucide-react'
import { useEffect, useMemo, useState } from 'react'

import { LineChart } from '../../components/charts'
import { Badge, Card, SectionTitle } from '../../components/controls'
import { EmptyState } from '../../components/feedback'
import { useI18n } from '../../i18n'
import { useStore } from '../../stores/createStore'
import { telemetryStore } from '../../stores/telemetry'
import { fmtBytes, fmtInt, fmtMb, fmtMs, fmtNum, fmtPercent } from '../../lib/format'

function Kpi({ label, value, unit, tone }: { label: string; value: string; unit?: string; tone?: string }) {
  return (
    <div className="loom-kpi">
      <p className="loom-kpi-label">{label}</p>
      <p
        className="tnum loom-kpi-value flex flex-wrap items-baseline gap-x-1"
        style={tone ? { color: tone } : undefined}
      >
        <span>{value}</span>
        {unit ? (
          <span className="font-sans text-[10px] font-normal tracking-normal text-[var(--text-tertiary)]">
            {unit}
          </span>
        ) : null}
      </p>
    </div>
  )
}

function ArenaLegend({ label, value, color }: { label: string; value: string; color: string }) {
  return (
    <div className="flex min-w-0 items-center gap-1.5">
      <span className="h-1.5 w-1.5 flex-none rounded-full" style={{ background: color }} />
      <span className="truncate text-[10px] text-[var(--text-tertiary)]">{label}</span>
      <span className="tnum ml-auto flex-none text-[10px] text-[var(--text-secondary)]">{value}</span>
    </div>
  )
}

export function MonitorView() {
  const { data } = useStore(telemetryStore)
  const { t } = useI18n()
  const [live, setLive] = useState<number[]>([])

  useEffect(() => {
    const rate = data?.perf.live_tok_s ?? 0
    if (rate > 0.5) setLive((previous) => [...previous, rate].slice(-32))
  }, [data])

  const series = useMemo(() => {
    const history = data?.perf_history ?? []
    const base = [
      { label: t('decode tok/s'), values: history.map((point) => point.tok_s) },
      { label: t('TTFT ms'), values: history.map((point) => point.ttft_ms) },
    ]
    if (live.length >= 2) base.push({ label: t('live tok/s'), values: live })
    return base
  }, [data, live, t])

  if (!data) {
    return (
      <div className="loom-page" data-view="monitor">
        <EmptyState
          icon={<Activity size={20} strokeWidth={1.5} />}
          title={t('Waiting for the engine')}
          body={t(
            'The monitor polls /v1/system/telemetry once a second. Nothing is drawn until the first sample arrives.',
          )}
        />
      </div>
    )
  }

  const used = data.memory?.vram_used_mb ?? 0
  const budget = data.memory?.vram_budget_mb ?? 0
  const active = Math.min(data.memory?.active_step_mb ?? 0, used)
  const other = Math.max(0, used - active)
  const free = Math.max(0, budget - used)
  const arena = budget || used || 1
  const pct = (value: number): string => `${Math.max(0, Math.min(100, (value / arena) * 100))}%`
  const queue = data.priority_queue
  const fidelity = data.fidelity.mode === 'approx' ? t('approx') : t('exact')

  return (
    <div className="loom-page" data-view="monitor">
      <div className="loom-page-head">
        <h1 className="text-[15px] font-semibold tracking-[-0.01em] text-[var(--text-primary)]">
          {t('Physical monitor')}
        </h1>
        <span className="min-w-0 truncate text-[10px] text-[var(--text-tertiary)]" title={data.device.name}>
          {data.device.name} · {data.backend} · {data.template}
        </span>
      </div>

      <div className="loom-kpi-grid">
        <Kpi label={t('Decode')} value={fmtNum(data.perf.tok_s)} unit="tok/s" />
        <Kpi label="TTFT" value={fmtMs(data.perf.ttft_ms)} />
        <Kpi label="η_bw" value={fmtPercent(data.perf.eta_bw, 1)} unit={t('of peak')} />
        <Kpi
          label={t('Fidelity · queue')}
          value={fidelity}
          unit={`i${queue.interactive} a${queue.agent} b${queue.background}`}
          tone={data.fidelity.mode === 'approx' ? 'var(--approx)' : 'var(--exact)'}
        />
      </div>

      <Card className="min-w-0 p-3 sm:p-4">
        <SectionTitle
          right={
            <span className="tnum text-[10px] text-[var(--text-tertiary)]">
              {t('{n} / 60 samples', { n: data.perf_history.length })}
            </span>
          }
        >
          {t('Perf history')}
        </SectionTitle>
        <LineChart series={series} emptyLabel={t('no samples yet')} />
      </Card>

      <Card className="min-w-0 p-3 sm:p-4">
        <SectionTitle
          right={
            <Badge tone={budget > 0 && used / budget > 0.9 ? 'approx' : 'neutral'}>
              {t('{n} arena', { n: fmtMb(budget) })}
            </Badge>
          }
        >
          {t('Unified VRAM arena')}
        </SectionTitle>
        <div className="flex h-2.5 w-full overflow-hidden rounded-full bg-[var(--bg-wash)]">
          <span style={{ width: pct(active), background: 'var(--chart-1)' }} title={t('active step')} />
          <span style={{ width: pct(other), background: 'var(--chart-2)' }} title={t('KV + scratch')} />
          <span
            className="min-w-0 flex-1"
            style={{ background: 'var(--border-strong)' }}
            title={t('free')}
          />
        </div>
        <div className="mt-2.5 grid grid-cols-1 gap-x-5 gap-y-1 sm:grid-cols-3">
          <ArenaLegend label={t('active step (weights)')} value={fmtMb(active)} color="var(--chart-1)" />
          <ArenaLegend label={t('KV + scratch')} value={fmtMb(other)} color="var(--chart-2)" />
          <ArenaLegend label={t('free')} value={fmtMb(free)} color="var(--border-strong)" />
        </div>
      </Card>

      <div className="loom-tri-grid">
        <Card className="min-w-0 p-3 sm:p-4">
          <p className="loom-kpi-label">{t('Radix')}</p>
          <p className="tnum mt-1.5 text-[12px] text-[var(--text-primary)]">
            {t('{n} hits · {m} reused', {
              n: fmtInt(data.radix.prefix_hits),
              m: fmtInt(data.radix.tokens_reused),
            })}
          </p>
          <p className="mt-0.5 truncate text-[10px] text-[var(--text-tertiary)]">
            {t('{n} blocks · {m} evictions', {
              n: fmtInt(data.radix.cached_blocks),
              m: fmtInt(data.radix.evictions),
            })}
          </p>
        </Card>
        <Card className="min-w-0 p-3 sm:p-4">
          <p className="loom-kpi-label">{t('KV tiering')}</p>
          <p className="tnum mt-1.5 text-[12px] text-[var(--text-primary)]">
            {t('{n} / {m} blocks free', {
              n: fmtInt(data.kv.blocks_free),
              m: fmtInt(data.kv.blocks_total),
            })}
          </p>
          <p className="mt-0.5 truncate text-[10px] text-[var(--text-tertiary)]">
            {t('tiering')} {t(data.kv.tiering ? 'on' : 'off')} · {t('sparse')}{' '}
            {t(data.kv.sparse ? 'on' : 'off')} · {t('swaps')} {fmtInt(data.kv.swaps_out)}/{fmtInt(data.kv.swaps_in)}
          </p>
        </Card>
        <Card className="min-w-0 p-3 sm:p-4">
          <p className="loom-kpi-label">{t('Cold storage')}</p>
          <p className="tnum mt-1.5 text-[12px] text-[var(--text-primary)]">
            {t('read {size}', { size: fmtBytes(data.kv.disk_read_bytes) })}
          </p>
          <p className="mt-0.5 truncate text-[10px] text-[var(--text-tertiary)]">
            {t('{n} steps · spec accept {p}', {
              n: fmtInt(data.scheduler.steps),
              p: fmtPercent(data.scheduler.spec_acceptance, 0),
            })}
          </p>
        </Card>
      </div>
    </div>
  )
}
