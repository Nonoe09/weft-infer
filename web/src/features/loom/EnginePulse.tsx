// The Engine Pulse: a compact live capsule that opens a deliberate engine console.
import { ChevronDown, Eye, Gauge, Power, RefreshCw, SlidersHorizontal, Sparkles } from 'lucide-react'
import { useEffect, useRef, useState } from 'react'
import { FixedPopover } from '../../components/FixedPopover'
import { HybridStatus } from '../../components/HybridStatus'
import { WeftMark } from '../../components/WeftMark'
import { loadingStageKey, useI18n } from '../../i18n'
import { useStore } from '../../stores/createStore'
import { catalogStore, unloadModel } from '../../stores/catalog'
import { caps, desktopStore } from '../../stores/desktop'
import { localEngineStore, refreshLocalEngine, startLocalEngine, stopLocalEngine } from '../../stores/localEngine'
import { telemetryStore } from '../../stores/telemetry'
import { ui } from '../../stores/ui'
import { LoadingStrip } from './LoadingStrip'

function shortModel(name: string): string {
  const base = name.split('/').pop() ?? name
  return base.replace(/\.gguf$/i, '').replace(/-Instruct/i, '')
}

export function EnginePulse({ compat }: { compat: boolean }) {
  const { data, connected } = useStore(telemetryStore)
  const { progress } = useStore(catalogStore)
  const { session } = useStore(desktopStore)
  const { status: sidecar, phase } = useStore(localEngineStore)
  const { t } = useI18n()
  const [open, setOpen] = useState(false)
  const [busy, setBusy] = useState(false)
  const anchor = useRef<HTMLButtonElement>(null)
  const lp = progress ?? data?.loading ?? null
  const loading = lp?.active === true
  const model = data?.model ?? session?.model ?? ''
  const shownModel = loading ? lp?.target_model || model : model
  const loadPct = Math.max(0, Math.min(100, lp?.progress ?? 0))
  const loadStage = t(loadingStageKey(lp?.stage ?? 'idle'))
  const used = data?.memory.vram_used_mb ?? 0
  const budget = data?.memory.vram_budget_mb ?? 0
  const pct = loading ? loadPct : budget > 0 ? Math.min(100, (used / budget) * 100) : 0
  const loaded = Boolean(data?.state.loaded && data?.model)
  const tok = loaded ? data?.perf.live_tok_s || data?.perf.tok_s || 0 : 0
  const history = loaded ? (data?.perf_history ?? []).slice(-18).map((point) => point.tok_s) : []
  const peak = Math.max(1, ...history)
  const dot = loading
    ? 'warn'
    : !connected || !data?.state.loaded
      ? 'bad'
      : data.fidelity.mode === 'approx'
        ? 'warn'
        : 'ok'
  useEffect(() => {
    if (open && caps.isDesktop) void refreshLocalEngine()
  }, [open])

  if (compat) {
    return (
      <button
        type="button"
        className="loom-pill max-w-[50vw]"
        aria-label={t('Switch model')}
        onClick={() => ui.openSwitcher(true)}
      >
        <span className="loom-dot ok" />
        <span className="truncate text-[var(--text-primary)]">
          {session?.model || t('OpenAI compatible')}
        </span>
        <ChevronDown size={11} className="text-[var(--text-tertiary)]" />
      </button>
    )
  }

  return (
    <div className="relative flex min-w-0 flex-none">
      <button
        ref={anchor}
        type="button"
        className="loom-pill min-w-0 max-w-[min(390px,58vw)]"
        aria-expanded={open}
        aria-label="Engine Pulse"
        title={t('Engine console')}
        onClick={() => setOpen((value) => !value)}
      >
        <span className={`loom-dot ${dot}${loading ? ' animate-pulse' : ''}`} />
        <span className="min-w-0 truncate text-[var(--text-primary)]">
          {shownModel ? shortModel(shownModel) : t('No model loaded')}
        </span>
        {!connected ? (
          <span data-testid="engine-offline" className="tnum hidden text-[10px] text-[var(--error-text)] sm:inline">
            {phase === 'starting' || sidecar?.starting ? t('Starting…') : data ? t('Reconnecting…') : t('Offline')}
          </span>
        ) : null}
        {loading ? (
          <span className="tnum hidden text-[10px] text-[var(--amber)] sm:inline">
            {loadStage} {Math.round(loadPct)}%
          </span>
        ) : data?.vision ? (
          <span className="hidden items-center gap-1 text-[var(--accent)] sm:flex" title={t('Vision')}>
            <Eye size={11} strokeWidth={1.8} />
          </span>
        ) : null}
        <span
          className="loom-vram hidden sm:block"
          title={
            loading
              ? `${loadStage} ${Math.round(loadPct)}% · ${((lp?.elapsed_ms ?? 0) / 1000).toFixed(1)}s`
              : `${t('VRAM')} ${used.toFixed(0)} / ${budget.toFixed(0)} MB`
          }
        >
          <span style={{ width: `${pct}%` }} />
        </span>
        <span className="tnum hidden text-[10px] text-[var(--text-secondary)] md:inline">
          {loading ? '' : tok > 0 ? `${tok.toFixed(1)} tok/s` : ''}
        </span>
        <ChevronDown size={11} strokeWidth={1.8} className="flex-none text-[var(--text-tertiary)]" />
      </button>

      <FixedPopover open={open} anchor={anchor} onClose={() => setOpen(false)} width={340} align="right" label={t('Engine console')} className="loom-engine-pop">
          <div className="loom-popover-section">
            <div className="flex items-start justify-between gap-3">
              <div className="min-w-0">
                <p className="text-[10px] uppercase tracking-[0.14em] text-[var(--text-tertiary)]">
                  {t('Engine')}
                </p>
                <p className="mt-1 flex min-w-0 items-center gap-1.5 text-[13px] font-medium text-[var(--text-primary)]">
                  <WeftMark size={16} />
                  <span className="min-w-0 truncate">
                    {shownModel ? shortModel(shownModel) : t('No model loaded')}
                  </span>
                </p>
                {loading ? (
                  <LoadingStrip
                    stage={lp?.stage ?? 'idle'}
                    progress={loadPct}
                    elapsedMs={lp?.elapsed_ms ?? 0}
                  />
                ) : null}
                <p className="mt-1 flex flex-wrap items-center gap-2 text-[10px] text-[var(--text-secondary)]">
                  <span className="loom-dot ok" />
                  {data?.backend || '—'} · {data?.state.loaded ? t('Ready') : t('Offline')}
                  {data?.vision ? (
                    <span className="rounded-full bg-[var(--accent-wash)] px-1.5 py-0.5 text-[var(--accent)]">
                      {t('Vision')}
                    </span>
                  ) : null}
                </p>
                <HybridStatus offload={data?.offload} className="mt-1.5 rounded-[var(--radius-sm)] bg-[var(--accent-wash)] px-2 py-1 text-[10px] text-[var(--accent)]" />
              </div>
              <button className="loom-iconbtn" onClick={() => setOpen(false)} aria-label={t('Close')}>
                <span aria-hidden="true">×</span>
              </button>
            </div>
          </div>
          <div className="loom-popover-section space-y-2">
            <div className="loom-kv">
              <span>{t('VRAM')}</span>
              <b>{used.toFixed(0)} / {budget.toFixed(0)} MB</b>
            </div>
            <div className="loom-bar">
              <span style={{ width: `${pct}%` }} />
            </div>
            <div className="loom-kv">
              <span>{t('Speed')}</span>
              <b>{tok > 0 ? `${tok.toFixed(1)} tok/s` : '—'}</b>
            </div>
            <div className="loom-kv">
              <span>{t('Context')}</span>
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
                <span className="text-[10px] text-[var(--text-tertiary)]">{t('Ready')}</span>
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
              <Sparkles size={12} /> {t('Models & load')}
            </button>
            <button
              className="loom-dock-tool justify-center"
              onClick={() => {
                setOpen(false)
                ui.setView('models')
              }}
            >
              <SlidersHorizontal size={12} /> {t('Context & KV')}
            </button>
          </div>

          <div className="loom-popover-section flex items-center justify-between gap-2">
            <div className="flex min-w-0 items-center gap-2" title={sidecar?.hint || undefined}>
              <span className={`loom-dot ${sidecar?.running ? 'ok' : ''}`} />
              <span className="truncate text-[11px] text-[var(--text-secondary)]">
                {t('Local sidecar')} · {phase === 'starting' || sidecar?.starting ? t('Starting…') : sidecar?.running ? t('Running') : t('Stopped')}
              </span>
            </div>
            {sidecar?.sidecar_available === false || sidecar?.external ? null : sidecar?.running ? (
              <button className="loom-dock-tool" onClick={() => void stopLocalEngine()}>
                <Power size={11} /> {t('Stop')}
              </button>
            ) : (
              <button className="loom-dock-tool" onClick={() => void startLocalEngine()}>
                <Power size={11} /> {t('Start')}
              </button>
            )}
          </div>

          <div className="loom-popover-section flex items-center justify-between gap-2">
            <p className="min-w-0 text-[10px] leading-relaxed text-[var(--text-tertiary)]">{t('Abort in-flight work and release the arena.')}</p>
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
              <Power size={11} /> {busy ? t('Loading…') : t('Unload')}
            </button>
          </div>
          <div className="loom-popover-section flex items-center justify-between text-[10px] text-[var(--text-tertiary)]">
            <span className="flex items-center gap-1">
              <Gauge size={11} /> {data?.device.name || '—'}
            </span>
            <span className="flex items-center gap-1">
              <RefreshCw size={10} /> {data?.state.loaded ? t('Done') : t('Offline')}
            </span>
          </div>
      </FixedPopover>
    </div>
  )
}
