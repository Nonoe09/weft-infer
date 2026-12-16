import { Loader2, Power, RefreshCw, Server } from 'lucide-react'
import { useEffect, useState } from 'react'

import { Button } from '../../components/controls'
import { useI18n } from '../../i18n'
import { useStore } from '../../stores/createStore'
import { catalogStore, refreshAll } from '../../stores/catalog'
import { caps, desktopStore } from '../../stores/desktop'
import {
  isLocalProfile,
  localEngineStore,
  refreshLocalEngine,
  startLocalEngine,
} from '../../stores/localEngine'
import { refreshTelemetry } from '../../stores/telemetry'

/** One friendly top-of-page status card replaces the repeated offline errors. */
export function LocalEngineCard() {
  const { offline } = useStore(catalogStore)
  const { profiles, activeProfileId } = useStore(desktopStore)
  const { status, phase, error } = useStore(localEngineStore)
  const { t } = useI18n()
  const [busy, setBusy] = useState(false)
  const active =
    profiles.find((profile) => profile.id === activeProfileId) ?? profiles.find((profile) => profile.is_active) ?? null
  const canStart = caps.isDesktop && isLocalProfile(active) && status?.sidecar_available === true
  const windows = status?.platform === 'windows' || (caps.isDesktop && status?.sidecar_available === false)
  const starting = busy || phase === 'starting' || status?.starting === true

  useEffect(() => {
    if (offline && caps.isDesktop) void refreshLocalEngine()
  }, [offline])

  if (!offline) return null
  const logs = (status?.log ?? []).slice(-2).join(' · ')
  const start = async (): Promise<void> => {
    setBusy(true)
    await startLocalEngine()
    setBusy(false)
  }
  const retry = async (): Promise<void> => {
    setBusy(true)
    await refreshAll()
    await refreshTelemetry()
    await refreshLocalEngine()
    setBusy(false)
  }

  return (
    <div
      data-testid="engine-offline-card"
      className="mb-3 flex min-w-0 flex-wrap items-center gap-2 rounded-[var(--radius-md)] border border-[var(--border-subtle)] bg-[var(--bg-surface)] px-3 py-2.5"
    >
      <div className="min-w-0 flex-1">
        <p className="text-[12px] font-medium text-[var(--text-primary)]">
          {canStart ? t('Local inference engine is not running') : t('Service offline')}
        </p>
        {canStart ? (
          <p className="mt-0.5 truncate text-[11px] text-[var(--text-secondary)]">
            {starting
              ? t('Starting local engine…')
              : status?.running
                ? `${t('Local engine')} · ${t('running')} :${status.port}`
                : status?.hint || ''}
          </p>
        ) : windows ? (
          <p className="mt-0.5 text-[11px] text-[var(--text-secondary)]">
            {t('Windows: connect a remote Linux server or local WSL2.')}
          </p>
        ) : null}
        {error ? <p className="mt-1 break-words text-[11px] text-[var(--error-text)]">{error}</p> : null}
        {logs && (starting || error) ? (
          <p className="mt-1 truncate font-mono text-[10px] text-[var(--text-tertiary)]" title={logs}>
            {logs}
          </p>
        ) : null}
      </div>
      {canStart ? (
        <Button
          variant="primary"
          disabled={starting}
          onClick={() => void start()}
          icon={starting ? <Loader2 size={12} className="animate-spin" /> : <Power size={12} strokeWidth={1.5} />}
        >
          {starting ? t('Starting…') : t('Start local engine')}
        </Button>
      ) : (
        <Button
          variant="primary"
          disabled={busy}
          onClick={() => void retry()}
          icon={<RefreshCw size={12} strokeWidth={1.5} />}
        >
          {t('Retry connection')}
        </Button>
      )}
      {caps.isDesktop ? (
        <Button
          variant="ghost"
          onClick={() => window.dispatchEvent(new CustomEvent('weft:open-profiles'))}
          icon={<Server size={12} strokeWidth={1.5} />}
        >
          {t('Switch connection')}
        </Button>
      ) : null}
    </div>
  )
}
