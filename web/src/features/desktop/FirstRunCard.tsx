// Cold-start guidance. The seeded profile points at a loopback engine that may not be
// running, so an empty transcript gets a card that says what to do instead of looking
// broken.

import { FolderOpen, Server } from 'lucide-react'

import { Button } from '../../components/controls'
import { useI18n } from '../../i18n'
import { useStore } from '../../stores/createStore'
import { bindWorkspace, caps, desktopStore } from '../../stores/desktop'
import { isLocalProfile, localEngineStore } from '../../stores/localEngine'

export function FirstRunCard() {
  const { profiles, activeProfileId } = useStore(desktopStore)
  const { status } = useStore(localEngineStore)
  const { t } = useI18n()
  const active =
    profiles.find((profile) => profile.id === activeProfileId) ?? profiles.find((profile) => profile.is_active) ?? null
  // A bundled local engine owns its own lifecycle/profile; never point it at the profile dialog.
  if (caps.isDesktop && isLocalProfile(active) && status?.sidecar_available === true) return null
  const hasKey = profiles.some((profile) => profile.has_key)

  return (
    <div className="mx-auto mt-10 w-full max-w-[520px] rounded-[var(--radius-md)] border border-[var(--border-subtle)] bg-[var(--bg-surface)] p-4">
      <p className="text-[13px] text-[var(--text-primary)]">{t('Point Studio at a model server')}</p>
      <p className="mt-1 text-[11px] leading-relaxed text-[var(--text-secondary)]">
        {t('No endpoint answered yet. Add a Weft engine (full console) or any OpenAI-compatible service such as Ollama, vLLM or llama.cpp, then send a message. Binding a folder additionally enables the file and shell tools.')}
      </p>
      <div className="mt-3 flex flex-wrap items-center gap-2">
        <Button
          variant="primary"
          icon={<Server size={13} strokeWidth={1.5} />}
          onClick={() => window.dispatchEvent(new CustomEvent('weft:open-profiles'))}
        >
          {hasKey ? t('Manage profiles') : t('Add a profile')}
        </Button>
        <Button
          variant="secondary"
          icon={<FolderOpen size={13} strokeWidth={1.5} />}
          onClick={() => void bindWorkspace()}
        >
          {t('Bind a folder')}
        </Button>
      </div>
    </div>
  )
}
