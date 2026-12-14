// Telemetry meters for the topbar. Split out so the shell can hide them wholesale for a
// profile that is not a Weft engine (a plain `/v1` endpoint reports no VRAM or tok/s).

import type { Telemetry } from '../../api/types'
import { Sparkline } from '../../components/charts'
import { Badge } from '../../components/controls'
import { fmtMb, fmtNum } from '../../lib/format'

export function Meters({ data, history }: { data: Telemetry | null; history: number[] }) {
  const used = data?.memory?.vram_used_mb ?? 0
  const budget = data?.memory?.vram_budget_mb ?? 0
  const ratio = budget > 0 ? Math.min(1, used / budget) : 0
  const approximate = data?.fidelity?.mode === 'approx'
  const speed = data && data.perf.tok_s > 0 ? `${fmtNum(data.perf.tok_s)} tok/s` : '—'

  return (
    <>
      {/* Narrow widths keep one compact capsule; the full block takes over at lg. */}
      <div
        className="flex flex-none items-center gap-1.5 rounded-full border border-[var(--border-subtle)] bg-[var(--bg-elevated)] px-2 py-0.5 sm:hidden"
        title="VRAM used / budget and current decode speed"
      >
        <span className="tnum text-[10px] text-[var(--text-secondary)]">{fmtMb(used)}</span>
        <span className="text-[9px] text-[var(--text-tertiary)]">·</span>
        <span className="tnum text-[10px] text-[var(--text-secondary)]">{speed}</span>
      </div>
      <div
        className="hidden flex-none items-center gap-1.5 rounded-full border border-[var(--border-subtle)] bg-[var(--bg-elevated)] px-2 py-0.5 sm:flex lg:hidden"
        title="VRAM used / budget and current decode speed"
      >
        <span className="tnum text-[10px] text-[var(--text-secondary)]">
          {fmtMb(used)} / {fmtMb(budget)}
        </span>
        <span className="text-[9px] text-[var(--text-tertiary)]">·</span>
        <span className="tnum text-[10px] text-[var(--text-secondary)]">{speed}</span>
      </div>

      <div className="hidden items-center gap-2 lg:flex" title="Unified VRAM arena">
        <span className="text-[10px] uppercase tracking-wide text-[var(--text-tertiary)]">VRAM</span>
        <span className="tnum text-[11px] text-[var(--text-secondary)]">
          {fmtMb(used)} / {fmtMb(budget)}
        </span>
        <span className="h-1 w-24 overflow-hidden rounded-full bg-[var(--bg-elevated)]">
          <span
            className="block h-full rounded-full"
            style={{
              width: `${ratio * 100}%`,
              background: ratio > 0.92 ? 'var(--approx)' : 'var(--chart-1)',
              transition: 'width var(--dur) var(--ease)',
            }}
          />
        </span>
      </div>

      <Badge
        tone={approximate ? 'approx' : 'exact'}
        title={approximate ? data?.fidelity.reasons || 'lossy path enabled' : 'bit-exact path'}
      >
        {approximate ? 'approx' : 'exact'}
      </Badge>

      <div className="hidden items-center gap-1.5 xl:flex" title="decode speed">
        <span className="tnum text-[11px] text-[var(--text-secondary)]">{speed}</span>
        <Sparkline values={history} width={64} height={16} stroke="var(--chart-2)" />
      </div>
    </>
  )
}
