import { ChevronDown, KeyRound, Power } from 'lucide-react'
import { useEffect, useMemo, useState } from 'react'

import type { Telemetry } from '../../api/types'
import { Badge, Button } from '../../components/controls'
import { Modal } from '../../components/Modal'
import { useStore } from '../../stores/createStore'
import { authStore, openAuth } from '../../stores/auth'
import { caps, desktopStore } from '../../stores/desktop'
import { unloadModel } from '../../stores/catalog'
import { clusterStore } from '../../stores/cluster'
import { telemetryStore } from '../../stores/telemetry'
import { ui, uiStore } from '../../stores/ui'
import { ModelSwitcher } from './ModelSwitcher'
import { Meters } from './Meters'
import { ProfileSwitcher } from '../desktop/ProfileSwitcher'

function stateDot(data: Telemetry | null): string {
  if (!data || !data.state.loaded) return 'border border-[var(--border-strong)]'
  return data.fidelity.mode === 'approx' ? 'bg-[var(--approx)]' : 'bg-[var(--exact)]'
}

export function Topbar() {
  const { data, connected } = useStore(telemetryStore)
  const cluster = useStore(clusterStore).data
  const auth = useStore(authStore)
  const { switcherOpen } = useStore(uiStore)
  const { profiles, session } = useStore(desktopStore)
  const active = profiles.find((profile) => profile.is_active) ?? profiles[0] ?? null
  // A compat profile has no telemetry, mesh or model manager: hide those controls instead
  // of rendering zeros and a permanent "offline" badge.
  const consoleMode = !caps.isDesktop || (active?.kind ?? 'weft') === 'weft'
  const [confirmUnload, setConfirmUnload] = useState(false)
  const [busy, setBusy] = useState(false)

  useEffect(() => {
    const onKey = (event: KeyboardEvent): void => {
      if ((event.metaKey || event.ctrlKey) && event.key.toLowerCase() === 'k') {
        event.preventDefault()
        ui.openSwitcher(!uiStore.get().switcherOpen)
      }
    }
    window.addEventListener('keydown', onKey)
    return () => window.removeEventListener('keydown', onKey)
  }, [])

  const history = useMemo(() => (data?.perf_history ?? []).slice(-32).map((p) => p.tok_s), [data])
  const keyTone = !auth.required ? 'neutral' : auth.hasKey && !auth.rejected ? 'exact' : 'approx'
  const keyTitle = !auth.required
    ? 'No API key required — click to store one anyway'
    : auth.hasKey && !auth.rejected
      ? 'API key stored and accepted — click to change or clear it'
      : 'This server requires an API key on /v1/* — click to enter it'
  const ctx = data?.context
  const ctxBadge =
    ctx && ctx.max_seq_len > 0 ? (
      <span className="flex flex-none items-center gap-1">
        <Badge
          tone="neutral"
          className="normal-case"
          title={`Model native limit ${ctx.model_max_context} tokens`}
        >
          {`${Math.max(1, Math.round(ctx.max_seq_len / 1024))}K ctx`}
        </Badge>
        {ctx.kv_tiered ? (
          <Badge
            tone="approx"
            className="normal-case"
            title="Tier-0 VRAM pin with RAM/SSD spill; Radix prefix cache off"
          >
            tiered KV
          </Badge>
        ) : null}
      </span>
    ) : null
  const meshBadge =
    cluster && cluster.mode !== 'single_node' ? (
      <button
        type="button"
        onClick={() => ui.setView('cluster')}
        title="Open the Cluster view"
        className="flex-none"
      >
        <Badge tone={cluster.mode === 'degraded_local' ? 'approx' : 'exact'} className="normal-case">
          {cluster.mode === 'degraded_local'
            ? `Degraded · Ep ${cluster.session_epoch}`
            : `PP · Ep ${cluster.session_epoch}`}
        </Badge>
      </button>
    ) : null

  return (
    <header className="flex h-[var(--topbar-h)] flex-none items-center gap-2 border-b border-[var(--border-subtle)] bg-[var(--bg-surface)] px-2 sm:gap-3 sm:px-3">
      <button
        type="button"
        onClick={() => ui.openSwitcher(true)}
        className="flex h-7 min-w-0 max-w-[160px] flex-none items-center gap-2 rounded-[var(--radius-sm)] border border-[var(--border-subtle)] bg-[var(--bg-elevated)] px-2 text-[12px] hover:border-[var(--border-strong)] sm:max-w-[240px] lg:max-w-[320px]"
        title="Switch model (Cmd/Ctrl+K)"
        aria-label="Switch model"
        aria-haspopup="dialog"
      >
        <span
          className={`h-1.5 w-1.5 flex-none rounded-full ${
            consoleMode ? stateDot(data) : 'bg-[var(--exact)]'
          }`}
        />
        <span className="truncate">
          {consoleMode ? data?.model || 'No model loaded' : session?.model || 'Pick a model'}
        </span>
        <span className="hidden flex-none text-[10px] text-[var(--text-tertiary)] sm:inline">⌘K</span>
        <ChevronDown size={12} strokeWidth={1.5} className="flex-none text-[var(--text-tertiary)]" />
      </button>

      <ProfileSwitcher />

      {consoleMode && !connected ? (
        <Badge tone="error" title={data ? 'engine unreachable' : undefined}>
          offline
        </Badge>
      ) : null}

      {consoleMode && meshBadge ? <div className="hidden flex-none sm:block">{meshBadge}</div> : null}
      {consoleMode && ctxBadge ? <div className="hidden flex-none sm:block">{ctxBadge}</div> : null}
      <div className="flex-1" />

      {consoleMode ? (
        <Meters data={data} history={history} />
      ) : (
        <Badge tone="neutral" title={active?.base_url}>
          openai-compatible
        </Badge>
      )}

      {!caps.isDesktop ? (
        <Button
          variant="ghost"
          onClick={openAuth}
          title={keyTitle}
          aria-label="API key"
          className={keyTone === 'approx' ? 'text-[var(--approx)]' : keyTone === 'exact' ? 'text-[var(--exact)]' : ''}
        >
          <KeyRound size={14} strokeWidth={1.5} />
        </Button>
      ) : null}

      {consoleMode ? (
        <Button
          variant="ghost"
          onClick={() => setConfirmUnload(true)}
          disabled={!data?.state.loaded}
          title="Unload model"
          aria-label="Unload model"
          icon={<Power size={14} strokeWidth={1.5} />}
        >
          <span className="hidden lg:inline">Unload</span>
        </Button>
      ) : null}

      <Modal
        open={confirmUnload}
        title="Unload model?"
        onClose={() => setConfirmUnload(false)}
        footer={
          <>
            <Button variant="ghost" onClick={() => setConfirmUnload(false)}>
              Cancel
            </Button>
            <Button
              variant="danger"
              disabled={busy}
              onClick={() => {
                setBusy(true)
                void unloadModel().finally(() => {
                  setBusy(false)
                  setConfirmUnload(false)
                })
              }}
            >
              {busy ? 'Unloading…' : 'Unload'}
            </Button>
          </>
        }
      >
        <p className="text-[12px] leading-relaxed text-[var(--text-secondary)]">
          In-flight generations are aborted and the arena is released. The console keeps
          polling, and a load can be started again from Models.
        </p>
      </Modal>

      <ModelSwitcher open={switcherOpen} onClose={() => ui.openSwitcher(false)} />
    </header>
  )
}
