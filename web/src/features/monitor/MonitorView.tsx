import { Activity } from 'lucide-react'
import { useEffect, useMemo, useState } from 'react'

import { LineChart } from '../../components/charts'
import { Badge, Card, SectionTitle } from '../../components/controls'
import { EmptyState } from '../../components/feedback'
import { useStore } from '../../stores/createStore'
import { telemetryStore } from '../../stores/telemetry'
import { fmtBytes, fmtInt, fmtMb, fmtMs, fmtNum, fmtPercent } from '../../lib/format'

function Kpi({ label, value, unit, tone }: { label: string; value: string; unit?: string; tone?: string }) {
  return (
    <Card className="p-3">
      <p className="text-[10px] uppercase tracking-wide text-[var(--text-tertiary)]">{label}</p>
      <p className="tnum mt-1 text-[24px] leading-none" style={tone ? { color: tone } : undefined}>
        {value}
        {unit ? <span className="ml-1 text-[11px] text-[var(--text-tertiary)]">{unit}</span> : null}
      </p>
    </Card>
  )
}

function Segment({ label, value, total, color }: { label: string; value: number; total: number; color: string }) {
  const pct = total > 0 ? Math.min(100, (value / total) * 100) : 0
  return (
    <div className="flex min-w-0 flex-1 flex-col gap-1">
      <div className="h-2 w-full overflow-hidden rounded-full bg-[var(--bg-elevated)]">
        <div className="h-full rounded-full" style={{ width: `${pct}%`, background: color }} />
      </div>
      <div className="flex items-center justify-between text-[10px] text-[var(--text-tertiary)]">
        <span>{label}</span>
        <span className="tnum">{fmtMb(value)}</span>
      </div>
    </div>
  )
}

export function MonitorView() {
  const { data } = useStore(telemetryStore)
  const [live, setLive] = useState<number[]>([])

  // One sample per poll while a request is actually decoding; the server computes the
  // rate from live token emission, so this is measured, not interpolated.
  useEffect(() => {
    const rate = data?.perf.live_tok_s ?? 0
    if (rate > 0.5) setLive((previous) => [...previous, rate].slice(-32))
  }, [data])

  const series = useMemo(() => {
    const history = data?.perf_history ?? []
    const base = [
      { label: 'decode tok/s', values: history.map((point) => point.tok_s) },
      { label: 'TTFT ms', values: history.map((point) => point.ttft_ms) },
    ]
    if (live.length >= 2) base.push({ label: 'live tok/s', values: live })
    return base
  }, [data, live])

  if (!data) {
    return (
      <div className="p-4">
        <EmptyState
          icon={<Activity size={20} strokeWidth={1.5} />}
          title="Waiting for the engine"
          body="The monitor polls /v1/system/telemetry once a second. Nothing is drawn until the first sample arrives."
        />
      </div>
    )
  }

  const used = data.memory.vram_used_mb
  const budget = data.memory.vram_budget_mb
  const active = Math.min(data.memory.active_step_mb, used)
  const other = Math.max(0, used - active)
  const queue = data.priority_queue

  return (
    <div className="scroll-y h-full p-4">
      <div className="mb-2 flex items-center justify-between">
        <SectionTitle>Physical monitor</SectionTitle>
        <span className="text-[10px] text-[var(--text-tertiary)]">
          {data.device.name} · {data.backend} · {data.template}
        </span>
      </div>

      <div className="mb-4 grid grid-cols-2 gap-2 xl:grid-cols-4">
        <Kpi label="Decode" value={fmtNum(data.perf.tok_s)} unit="tok/s" />
        <Kpi label="TTFT" value={fmtMs(data.perf.ttft_ms)} />
        <Kpi label="η_bw" value={fmtPercent(data.perf.eta_bw, 1)} unit="of peak" />
        <Kpi
          label="Fidelity · queue"
          value={data.fidelity.mode}
          unit={`i${queue.interactive} a${queue.agent} b${queue.background}`}
          tone={data.fidelity.mode === 'approx' ? 'var(--approx)' : 'var(--exact)'}
        />
      </div>

      <Card className="mb-4 p-3">
        <SectionTitle
          right={
            <span className="tnum text-[10px] text-[var(--text-tertiary)]">
              {data.perf_history.length} / 60 samples
            </span>
          }
        >
          Perf history
        </SectionTitle>
        <LineChart series={series} />
      </Card>

      <Card className="mb-4 p-3">
        <SectionTitle
          right={<Badge tone={budget > 0 && used / budget > 0.9 ? 'approx' : 'neutral'}>{fmtMb(budget)} arena</Badge>}
        >
          Unified VRAM arena
        </SectionTitle>
        <div className="flex gap-4">
          <Segment label="active step (weights)" value={active} total={budget || used} color="var(--chart-1)" />
          <Segment label="KV + scratch" value={other} total={budget || used} color="var(--chart-2)" />
          <Segment
            label="free"
            value={Math.max(0, budget - used)}
            total={budget || used}
            color="var(--border-strong)"
          />
        </div>
      </Card>

      <div className="grid grid-cols-1 gap-2 md:grid-cols-3">
        <Card className="p-3">
          <p className="text-[10px] uppercase tracking-wide text-[var(--text-tertiary)]">Radix</p>
          <p className="tnum mt-1 text-[12px]">
            {fmtInt(data.radix.prefix_hits)} hits · {fmtInt(data.radix.tokens_reused)} reused
          </p>
          <p className="text-[10px] text-[var(--text-tertiary)]">
            {fmtInt(data.radix.cached_blocks)} blocks · {fmtInt(data.radix.evictions)} evictions
          </p>
        </Card>
        <Card className="p-3">
          <p className="text-[10px] uppercase tracking-wide text-[var(--text-tertiary)]">KV tiering</p>
          <p className="tnum mt-1 text-[12px]">
            {fmtInt(data.kv.blocks_free)} / {fmtInt(data.kv.blocks_total)} blocks free
          </p>
          <p className="text-[10px] text-[var(--text-tertiary)]">
            tiering {data.kv.tiering ? 'on' : 'off'} · sparse {data.kv.sparse ? 'on' : 'off'} · swaps{' '}
            {fmtInt(data.kv.swaps_out)}/{fmtInt(data.kv.swaps_in)}
          </p>
        </Card>
        <Card className="p-3">
          <p className="text-[10px] uppercase tracking-wide text-[var(--text-tertiary)]">Cold storage</p>
          <p className="tnum mt-1 text-[12px]">{fmtBytes(data.kv.disk_read_bytes)} read</p>
          <p className="text-[10px] text-[var(--text-tertiary)]">
            {fmtInt(data.scheduler.steps)} steps · spec accept {fmtPercent(data.scheduler.spec_acceptance, 0)}
          </p>
        </Card>
      </div>
    </div>
  )
}
