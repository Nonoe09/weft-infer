// Sidebar connection switcher. The popover is portalled and clamped to the viewport.
import { Check, ChevronDown, Server } from 'lucide-react'
import { useEffect, useRef, useState } from 'react'

import { FixedPopover } from '../../components/FixedPopover'
import { useI18n } from '../../i18n'
import { useStore } from '../../stores/createStore'
import { activateProfile, caps, desktopStore } from '../../stores/desktop'
import {
  localEngineStore,
  refreshLocalEngine,
  startLocalEngine,
  stopLocalEngine,
} from '../../stores/localEngine'
import { ProfileDialog } from './ProfileDialog'

export function ProfileSwitcher() {
  const { profiles, activeProfileId } = useStore(desktopStore)
  const { status: sidecar, phase } = useStore(localEngineStore)
  const { t } = useI18n()
  const [open, setOpen] = useState(false)
  const [manage, setManage] = useState(false)
  const [sideBusy, setSideBusy] = useState(false)
  const trigger = useRef<HTMLButtonElement>(null)
  const active = profiles.find((p) => p.id === activeProfileId) ?? profiles[0] ?? null

  useEffect(() => {
    if (caps.isDesktop && open) void refreshLocalEngine()
  }, [open])

  const toggleEngine = async (): Promise<void> => {
    if (!caps.isDesktop) return
    setSideBusy(true)
    try {
      if (sidecar?.running && !sidecar.external) await stopLocalEngine()
      else await startLocalEngine()
    } finally {
      await refreshLocalEngine()
      setSideBusy(false)
    }
  }

  useEffect(() => {
    const openManager = (): void => {
      setOpen(false)
      setManage(true)
    }
    window.addEventListener('weft:open-profiles', openManager)
    return () => window.removeEventListener('weft:open-profiles', openManager)
  }, [])

  if (!caps.nativeProfiles) return null

  return (
    <div className="flex-none">
      <button
        ref={trigger}
        type="button"
        onClick={() => setOpen((value) => !value)}
        aria-expanded={open}
        aria-label={t('Profile')}
        title={active ? `${active.name === 'Local weft' ? t('Local weft') : active.name} · ${active.base_url}` : t('No connections yet.')}
        className="flex h-6 max-w-[180px] items-center gap-1.5 rounded-full border border-[var(--border-subtle)] bg-[var(--bg-elevated)] px-2 text-[11px] text-[var(--text-secondary)] hover:border-[var(--border-strong)] hover:text-[var(--text-primary)]"
      >
        <Server size={12} strokeWidth={1.5} className="flex-none text-[var(--text-tertiary)]" />
        <span className="min-w-0 truncate">{active ? (active.name === 'Local weft' ? t('Local weft') : active.name) : t('Add connection')}</span>
        <ChevronDown size={11} strokeWidth={1.5} className="flex-none text-[var(--text-tertiary)]" />
      </button>

      <FixedPopover
        open={open}
        anchor={trigger}
        onClose={() => setOpen(false)}
        width={260}
        align="left"
        prefer="top"
        label={t('Connection profiles')}
        className="loom-profile-pop p-1"
      >
        <p className="px-2 py-1 text-[10px] uppercase tracking-[0.06em] text-[var(--text-tertiary)]">
          {t('Connection profiles')}
        </p>
        {profiles.length === 0 ? (
          <p className="px-2 py-2 text-[11px] text-[var(--text-tertiary)]">{t('No connections yet.')}</p>
        ) : null}
        {profiles.map((profile) => (
          <button
            key={profile.id}
            type="button"
            onClick={() => {
              void activateProfile(profile.id)
              setOpen(false)
            }}
            className="flex w-full items-center gap-2 rounded-[var(--radius-sm)] px-2 py-1.5 text-left hover:bg-[var(--bg-hover)]"
          >
            <span className="min-w-0 flex-1">
              <span className="block truncate text-[12px] text-[var(--text-primary)]">
                {profile.name === 'Local weft' ? t('Local weft') : profile.name}
              </span>
              <span className="block truncate font-mono text-[10px] text-[var(--text-tertiary)]">
                {profile.base_url}
              </span>
            </span>
            {profile.id === activeProfileId ? (
              <Check size={12} strokeWidth={2} className="flex-none text-[var(--exact)]" />
            ) : null}
          </button>
        ))}
        <div className="my-1 border-t border-[var(--border-subtle)]" />
        <div className="flex items-center gap-1.5 px-2 py-1">
          <span
            className="min-w-0 flex-1 truncate text-[10px] text-[var(--text-tertiary)]"
            title={sidecar?.hint || undefined}
          >
            {t('Local engine')} ·{' '}
            {phase === 'starting' || sidecar?.starting
              ? t('Starting…')
              : sidecar?.running
                ? `${t('running')} :${sidecar.port}`
                : t('stopped')}
          </span>
          {sidecar?.sidecar_available === false || sidecar?.external ? null : (
            <button
              type="button"
              disabled={sideBusy || phase === 'starting' || sidecar?.starting === true}
              onClick={() => void toggleEngine()}
              className="rounded-[var(--radius-sm)] px-1.5 py-0.5 text-[10px] text-[var(--text-secondary)] hover:bg-[var(--bg-hover)] hover:text-[var(--text-primary)]"
            >
              {sideBusy ? '…' : sidecar?.running ? t('Stop') : t('Start')}
            </button>
          )}
        </div>
        <div className="my-1 border-t border-[var(--border-subtle)]" />
        <button
          type="button"
          onClick={() => {
            setOpen(false)
            setManage(true)
          }}
          className="w-full rounded-[var(--radius-sm)] px-2 py-1.5 text-left text-[11px] text-[var(--text-secondary)] hover:bg-[var(--bg-hover)] hover:text-[var(--text-primary)]"
        >
          {t('Manage connections…')}
        </button>
      </FixedPopover>

      <ProfileDialog open={manage} onClose={() => setManage(false)} />
    </div>
  )
}
