// Permission mode segmented control for the Loom dock.
import type { PermissionMode } from '../../api/desktop'
import { useI18n } from '../../i18n'

const MODES: Array<{ id: PermissionMode; key: 'Plan' | 'Ask' | 'Auto' }> = [
  { id: 'plan', key: 'Plan' },
  { id: 'ask', key: 'Ask' },
  { id: 'auto_edit', key: 'Auto' },
]

export function PermissionModeSeg({
  mode,
  bound,
  onChoose,
}: {
  mode: PermissionMode
  bound: boolean
  onChoose: (mode: PermissionMode) => void
}) {
  const { t } = useI18n()
  return (
    <div className="loom-seg" role="group" aria-label={t('Permission mode')}>
      {MODES.map((entry) => (
        <button
          key={entry.id}
          type="button"
          aria-pressed={bound && mode === entry.id}
          aria-disabled={!bound}
          title={bound ? undefined : t('Bind a folder first: tools stay off in pure chat.')}
          onClick={() => onChoose(entry.id)}
          className={bound ? '' : 'opacity-60'}
        >
          {t(entry.key)}
        </button>
      ))}
    </div>
  )
}
