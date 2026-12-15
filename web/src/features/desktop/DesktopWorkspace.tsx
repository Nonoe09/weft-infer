// Desktop workspace: the transcript and Loom Dock only. Navigation lives in the shell.
import { useI18n } from '../../i18n'
import { useStore } from '../../stores/createStore'
import { desktopStore } from '../../stores/desktop'
import { DesktopChat } from './DesktopChat'
import { LoomDock } from '../loom/LoomDock'
import { DropOverlay } from '../loom/DropOverlay'

export function DesktopWorkspace() {
  const { booted, error } = useStore(desktopStore)
  const { t } = useI18n()

  return (
    <section className="loom-workspace">
      {error ? (
        <p className="mx-auto mt-2 max-w-[760px] rounded-[var(--radius-sm)] bg-[var(--badge-error-bg)] px-3 py-1.5 text-[11px] text-[var(--error-text)]">
          {error}
        </p>
      ) : null}
      {booted ? (
        <>
          <DesktopChat />
          <LoomDock />
          <DropOverlay />
        </>
      ) : (
        <div className="flex min-h-0 flex-1 items-center justify-center">
          <p className="text-[12px] text-[var(--text-tertiary)]">{t('Opening the local session store…')}</p>
        </div>
      )}
    </section>
  )
}
