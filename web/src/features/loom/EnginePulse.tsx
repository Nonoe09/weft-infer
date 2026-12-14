// The Engine Pulse: a compact live capsule that opens a deliberate engine console.
import { ChevronDown, Eye, Gauge, Power, RefreshCw, SlidersHorizontal, Sparkles } from 'lucide-react'
import { useEffect, useRef, useState } from 'react'

import { desktop, type SidecarStatus } from '../../api/desktop'
import { WeftMark } from '../../components/WeftMark'
import { useI18n } from '../../i18n'
import { useStore } from '../../stores/createStore'
import { unloadModel } from '../../stores/catalog'
import { caps, desktopStore } from '../../stores/desktop'
import { telemetryStore } from '../../stores/telemetry'
import { ui } from '../../stores/ui'

function shortModel(name: string): string {
  const base = name.split('/').pop() ?? name
  return base.replace(/\.gguf$/i, '').replace(/-Instruct/i, '')
}

export function EnginePulse({ compat }: { compat: boolean }) {
  const { data, connected } = useStore(telemetryStore)
  const { session } = useStore(desktopStore)
  const { t } = useI18n()
  const [open, setOpen] = useState(false)
  const [busy, setBusy] = useState(false)
  const [sidecar, setSidecar] = useState<SidecarStatus | null>(null)
  const pop = useRef<HTMLDivElement>(null)
  const model = data?.model ?? session?.model ?? ''
  const used = data?.memory.vram_used_mb ?? 0
  const budget = data?.memory.vram_budget_mb ?? 0
  const pct = budget > 0 ? Math.min(100, (used / budget) * 100) : 0
  const tok = data?.perf.live_tok_s || data?.perf.tok_s || 0
  const history = (data?.perf_history ?? []).slice(-18).map((point) => point.tok_s)
  const peak = Math.max(1, ...history)
  const dot = !connected || !data?.state.loaded ? 'bad' : data.fidelity.mode === 'approx' ? 'warn' : 'ok'

  useEffect(() => {
    if (!open) return
    const close = (event: PointerEvent): void => {
      if (!pop.current?.contains(event.target as Node)) setOpen(false)
    }
    document.addEventListener('pointerdown', close)
    return () => document.removeEventListener('pointerdown', close)
  }, [open])

  useEffect(() => {
    if (!open || !caps.isDesktop) return
    void desktop.sidecar.status().then(setSidecar).catch(() => setSidecar(null))
  }, [open])

  if (compat) {
    return (
      <button
        type="button"
        className="loom-pill max-w-[50vw]"
        aria-label={t('top.switchModel')}
        onClick={() => ui.openSwitcher(true)}
      >
        <span className="loom-dot ok" />
        <span className="truncate text-[var(--text-primary)]" data-no-i18n>
          {session?.model || t('top.compat')}
        </span>
        <ChevronDown size={11} className="text-[var(--text-tertiary)]" />
      </button>
    )
  }

  return (
    <div className="relative flex min-w-0 flex-none" ref={pop}>
      <button
        type="button"
        className="loom-pill min-w-0 max-w-[min(390px,58vw)]"
        aria-expanded={open}
        aria-label="Engine Pulse"
        title={t('top.engineConsole')}
        onClick={() => setOpen((value) => !value)}
      >
        <span className={`loom-dot ${dot}`} />
        <span className="min-w-0 truncate text-[var(--text-primary)]" data-no-i18n>
          {model ? shortModel(model) : t('top.noModel')}
        </span>
        {data?.vision ? (
          <span className="hidden items-center gap-1 text-[var(--accent)] sm:flex" title={t('top.vision')}>
            <Eye size={11} strokeWidth={1.8} />
          </span>
        ) : null}
        <span
          className="loom-vram hidden sm:block"
          title={`${t('top.vram')} ${used.toFixed(0)} / ${budget.toFixed(0)} MB`}
        >
          <span style={{ width: `${pct}%` }} />
        </span>
        <span className="tnum hidden text-[10px] text-[var(--text-secondary)] md:inline" data-no-i18n>
          {tok > 0 ? `${tok.toFixed(1)} tok/s` : ''}
        </span>
        <ChevronDown size={11} strokeWidth={1.8} className="flex-none text-[var(--text-tertiary)]" />
      </button>

      {open ? (
        <div className="loom-popover" role="dialog" aria-label={t('top.engineConsole')}>
          <div className="loom-popover-section">
            <div className="flex items-start justify-between gap-3">
              <div className="min-w-0">
                <p className="text-[10px] uppercase tracking-[0.14em] text-[var(--text-tertiary)]">
                  {t('top.engine')}
                </p>
                <p className="mt-1 flex min-w-0 items-center gap-1.5 text-[13px] font-medium text-[var(--text-primary)]">
                  <WeftMark size={16} />
                  <span className="min-w-0 truncate" data-no-i18n>
                    {model ? shortModel(model) : t('top.noModel')}
                  </span>
                </p>
                <p className="mt-1 flex flex-wrap items-center gap-2 text-[10px] text-[var(--text-secondary)]">
                  <span className="loom-dot ok" />
                  {data?.backend || '—'} · {data?.state.loaded ? t('top.ready') : t('top.offline')}
                  {data?.vision ? (
                    <span className="rounded-full bg-[var(--accent-wash)] px-1.5 py-0.5 text-[var(--accent)]">
                      {t('top.vision')}
                    </span>
                  ) : null}
                </p>
              </div>
              <button className="loom-iconbtn" onClick={() => setOpen(false)} aria-label={t('common.close')}>
                <span aria-hidden="true">×</span>
              </button>
            </div>
          </div>

          <div className="loom-popover-section space-y-2">
            <div className="loom-kv">
              <span>{t('top.vram')}</span>
              <b>{used.toFixed(0)} / {budget.toFixed(0)} MB</b>
            </div>
            <div className="loom-bar">
              <span style={{ width: `${pct}%` }} />
            </div>
            <div className="loom-kv">
              <span>{t('top.speed')}</span>
              <b>{tok > 0 ? `${tok.toFixed(1)} tok/s` : '—'}</b>
            </div>
            <div className="loom-kv">
              <span>{t('top.context')}</span>
              <b>{data?.context.max_seq_len ? `${Math.round(data.context.max_seq_len / 1024)}K` : '—'}</b>
            </div>
            <div className="flex h-7 items-end gap-[2px]">
              {history.length > 0 ? (
                history.map((value, index) => (
                  <span
                    key={index}
                    className="flex-1 rounded-t-[1px] bg-[var(--accent)] opacity-60"
                    style={{ height: `${Math.max(2, (value / peak) * 26)}px` }}
                  />
                ))
              ) : (
                <span className="text-[10px] text-[var(--text-tertiary)]">{t('top.ready')}</span>
              )}
            </div>
          </div>

          <div className="loom-popover-section grid grid-cols-2 gap-1.5">
            <button
              className="loom-dock-tool justify-center"
              onClick={() => {
                setOpen(false)
                ui.openSwitcher(true)
              }}
            >
              <Sparkles size={12} /> {t('top.models')}
            </button>
            <button
              className="loom-dock-tool justify-center"
              onClick={() => {
                setOpen(false)
                ui.setView('models')
              }}
            >
              <SlidersHorizontal size={12} /> {t('top.sessionParams')}
            </button>
          </div>

          <div className="loom-popover-section flex items-center justify-between gap-2">
            <div className="flex min-w-0 items-center gap-2">
              <span className={`loom-dot ${sidecar?.running ? 'ok' : ''}`} />
              <span className="truncate text-[11px] text-[var(--text-secondary)]">
                {t('top.sidecar')} · {sidecar?.running ? t('top.sidecarRunning') : t('top.sidecarStopped')}
              </span>
            </div>
            {sidecar?.running ? (
              <button className="loom-dock-tool" onClick={() => void desktop.sidecar.stop().then(setSidecar)}>
                <Power size={11} /> {t('top.sidecarStop')}
              </button>
            ) : (
              <button className="loom-dock-tool" onClick={() => void desktop.sidecar.start().then(setSidecar)}>
                <Power size={11} /> {t('top.sidecarStart')}
              </button>
            )}
          </div>

          <div className="loom-popover-section flex items-center justify-between gap-2">
            <p className="min-w-0 text-[10px] leading-relaxed text-[var(--text-tertiary)]">{t('top.unloadHint')}</p>
            <button
              className="loom-chip flex-none text-[var(--error-text)]"
              disabled={busy || !data?.state.loaded}
              onClick={() => {
                setBusy(true)
                void unloadModel().finally(() => {
                  setBusy(false)
                  setOpen(false)
                })
              }}
            >
              <Power size={11} /> {busy ? t('common.loading') : t('common.unload')}
            </button>
          </div>
          <div className="loom-popover-section flex items-center justify-between text-[10px] text-[var(--text-tertiary)]">
            <span className="flex items-center gap-1">
              <Gauge size={11} /> {data?.device.name || '—'}
            </span>
            <span className="flex items-center gap-1">
              <RefreshCw size={10} /> {data?.state.loaded ? t('common.done') : t('top.offline')}
            </span>
          </div>
        </div>
      ) : null}
    </div>
  )
}
