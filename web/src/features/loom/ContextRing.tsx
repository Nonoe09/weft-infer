// Minimal context ring in the composer tool row: 14px SVG ring + tabular percentage.
// Opens ContextPopover and refreshes on turn/compaction events.
import { useCallback, useEffect, useRef, useState } from 'react'

import { desktop, type AgentEvent, type ContextInspect } from '../../api/desktop'
import { listenHost } from '../../api/hostBridge'
import { useI18n } from '../../i18n'
import { fmtInt } from '../../lib/format'
import { caps } from '../../stores/desktop'
import { ui } from '../../stores/ui'
import { ContextPopover } from './ContextPopover'

function describe(error: unknown): string {
  return error instanceof Error ? error.message : String(error)
}

export function ContextRing({ sessionId }: { sessionId: string }) {
  const { t } = useI18n()
  const [data, setData] = useState<ContextInspect | null>(null)
  const [error, setError] = useState('')
  const [open, setOpen] = useState(false)
  const [compacting, setCompacting] = useState(false)
  const anchor = useRef<HTMLButtonElement>(null)

  const refresh = useCallback(async (): Promise<void> => {
    if (!sessionId) return
    try {
      const next = await desktop.context.inspect(sessionId)
      setData(next)
      setError('')
    } catch (err) {
      setError(describe(err))
    }
  }, [sessionId])

  useEffect(() => {
    setOpen(false)
    setData(null)
    void refresh()
  }, [refresh])

  useEffect(() => {
    if (!caps.isDesktop) return
    let dead = false
    let unlisten: (() => void) | undefined
    void listenHost<AgentEvent>('agent:event', (event) => {
      if (dead || event.session_id !== sessionId) return
      if (event.type === 'turn_end' || event.type === 'compacted' || event.type === 'tool') {
        void refresh()
      }
    }).then((stop) => {
      if (dead) stop()
      else unlisten = stop
    })
    return () => {
      dead = true
      unlisten?.()
    }
  }, [sessionId, refresh])

  const compact = async (): Promise<void> => {
    if (!sessionId || compacting) return
    setCompacting(true)
    try {
      const result = await desktop.context.compact(sessionId)
      await refresh()
      if (result.compacted) {
        ui.toast(
          t('Compacted · {n} tokens freed', { n: fmtInt(result.released_tokens) }),
          'success',
        )
      } else {
        ui.toast(t('Nothing older to compact'), 'info')
      }
    } catch (err) {
      ui.toast(describe(err), 'error')
    } finally {
      setCompacting(false)
    }
  }

  const pct = data ? Math.max(0, Math.min(100, data.used_pct)) : 0
  const tone = pct > 88 ? 'high' : pct >= 70 ? 'warm' : 'calm'
  const stroke =
    tone === 'high' ? 'var(--error)' : tone === 'warm' ? 'var(--amber)' : 'var(--text-tertiary)'
  const radius = 5.5
  const circumference = 2 * Math.PI * radius
  const dash = `${(pct / 100) * circumference} ${circumference}`

  return (
    <>
      <button
        ref={anchor}
        type="button"
        className={`loom-ctx-ring ${tone}`}
        aria-label={data ? t('Context usage {pct}%', { pct: Math.round(pct) }) : t('Context usage')}
        aria-expanded={open}
        title={t('Context usage')}
        onClick={() => {
          setOpen((value) => !value)
          if (!open) void refresh()
        }}
      >
        <svg width="14" height="14" viewBox="0 0 14 14" aria-hidden="true">
          <circle cx="7" cy="7" r={radius} fill="none" stroke="var(--border-strong)" strokeWidth="1.8" />
          {data ? (
            <circle
              cx="7"
              cy="7"
              r={radius}
              fill="none"
              stroke={stroke}
              strokeWidth="1.8"
              strokeLinecap="round"
              strokeDasharray={dash}
              transform="rotate(-90 7 7)"
            />
          ) : null}
        </svg>
        <span className="tnum">{data ? `${Math.round(pct)}%` : '—'}</span>
      </button>
      <ContextPopover
        open={open}
        anchor={anchor}
        onClose={() => setOpen(false)}
        data={data}
        error={error}
        compacting={compacting}
        onCompact={() => void compact()}
      />
    </>
  )
}
