// Topbar profile pill: one click switches the whole session between the 102 workstation
// and a local engine. Rendered only when the native profile store exists.

import { Check, ChevronDown, Server } from 'lucide-react'
import { useEffect, useRef, useState } from 'react'

import { useStore } from '../../stores/createStore'
import { activateProfile, caps, desktopStore } from '../../stores/desktop'
import { desktop, type SidecarStatus } from '../../api/desktop'
import { ProfileDialog } from './ProfileDialog'

export function ProfileSwitcher() {
  const { profiles, activeProfileId } = useStore(desktopStore)
  const [open, setOpen] = useState(false)
  const [manage, setManage] = useState(false)
  const [sidecar, setSidecar] = useState<SidecarStatus | null>(null)
  const [sideBusy, setSideBusy] = useState(false)
  const anchor = useRef<HTMLDivElement>(null)
  const active = profiles.find((p) => p.id === activeProfileId) ?? null

  useEffect(() => {
    if (!caps.isDesktop) return
    void desktop.sidecar.status().then(setSidecar).catch(() => setSidecar(null))
  }, [])

  const toggleEngine = async (): Promise<void> => {
    setSideBusy(true)
    try {
      setSidecar(sidecar?.running ? await desktop.sidecar.stop() : await desktop.sidecar.start())
    } catch {
      setSidecar(await desktop.sidecar.status().catch(() => null))
    } finally {
      setSideBusy(false)
    }
  }

  useEffect(() => {
    if (!open) return
    const onDown = (event: MouseEvent): void => {
      if (anchor.current && !anchor.current.contains(event.target as Node)) setOpen(false)
    }
    const onKey = (event: KeyboardEvent): void => {
      if (event.key === 'Escape') setOpen(false)
    }
    document.addEventListener('mousedown', onDown)
    window.addEventListener('keydown', onKey)
    return () => {
      document.removeEventListener('mousedown', onDown)
      window.removeEventListener('keydown', onKey)
    }
  }, [open])

  useEffect(() => {
    // A 401 or a missing profile surfaces through the console; the fix lives here.
    const openManager = (): void => {
      setOpen(false)
      setManage(true)
    }
    window.addEventListener('weft:open-profiles', openManager)
    return () => window.removeEventListener('weft:open-profiles', openManager)
  }, [])

  if (!caps.nativeProfiles) return null

  return (
    <div ref={anchor} className="relative flex-none">
      <button
        type="button"
        onClick={() => setOpen((value) => !value)}
        aria-expanded={open}
        title={active ? `${active.name} · ${active.base_url}` : 'No profile configured'}
        className="flex h-6 max-w-[180px] items-center gap-1.5 rounded-full border border-[var(--border-subtle)] bg-[var(--bg-elevated)] px-2 text-[11px] text-[var(--text-secondary)] hover:border-[var(--border-strong)] hover:text-[var(--text-primary)]"
      >
        <Server size={12} strokeWidth={1.5} className="flex-none text-[var(--text-tertiary)]" />
        <span className="min-w-0 truncate">{active?.name ?? 'Add profile'}</span>
        <ChevronDown size={11} strokeWidth={1.5} className="flex-none text-[var(--text-tertiary)]" />
      </button>

      {open ? (
        <div className="absolute right-0 bottom-full z-30 mb-1 w-[260px] rounded-[var(--radius-md)] border border-[var(--border-subtle)] bg-[var(--bg-surface)] p-1 shadow-[var(--shadow-overlay)]">
          <p className="px-2 py-1 text-[10px] uppercase tracking-[0.06em] text-[var(--text-tertiary)]">
            Service profiles
          </p>
          {profiles.length === 0 ? (
            <p className="px-2 py-2 text-[11px] text-[var(--text-tertiary)]">No profiles yet.</p>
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
                <span className="block truncate text-[12px] text-[var(--text-primary)]">{profile.name}</span>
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
            <span className="min-w-0 flex-1 truncate text-[10px] text-[var(--text-tertiary)]">
              Local engine {sidecar?.running ? `· :${sidecar.port}` : '· stopped'}
            </span>
            <button
              type="button"
              disabled={sideBusy}
              onClick={() => void toggleEngine()}
              className="rounded-[var(--radius-sm)] px-1.5 py-0.5 text-[10px] text-[var(--text-secondary)] hover:bg-[var(--bg-hover)] hover:text-[var(--text-primary)]"
            >
              {sideBusy ? '…' : sidecar?.running ? 'Stop' : 'Start'}
            </button>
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
            Manage profiles…
          </button>
        </div>
      ) : null}

      <ProfileDialog open={manage} onClose={() => setManage(false)} />
    </div>
  )
}
