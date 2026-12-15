// Context shelf inside the dock: clickable bound-folder chip and pending attachments.
import { useI18n } from '../../i18n'
import type { DesktopSession } from '../../api/desktop'
import type { AttachmentIntake } from '../desktop/useAttachments'
import { AttachmentStrip } from '../desktop/AttachmentStrip'
import { WorkspaceChip } from './WorkspaceChip'
import { VisionHint } from './VisionHint'

export function LoomDockContext({
  session,
  attachments,
  entries,
  onUnbind,
}: {
  session: DesktopSession | null
  attachments: AttachmentIntake
  entries: number
  onUnbind: () => void
}) {
  const { t } = useI18n()
  const bound = Boolean(session?.workspace_root)
  if (!bound && attachments.items.length === 0 && !attachments.error) return null

  return (
    <div className="loom-dock-context">
      <div className="flex flex-wrap items-center gap-1.5">
        {bound ? (
          <WorkspaceChip
            root={session?.workspace_root ?? ''}
            entries={entries}
            sessionId={session?.id ?? ''}
            onUnbind={onUnbind}
          />
        ) : null}
        {attachments.items.length > 0 ? (
          <AttachmentStrip items={attachments.items} onRemove={attachments.remove} />
        ) : null}
      </div>
      <VisionHint
        hasImage={attachments.items.some(
          (item) => item.kind === 'image' || item.mime.startsWith('image/'),
        )}
      />
      {attachments.error ? (
        <p className="mt-1 flex items-center gap-2 text-[10px] text-[var(--error-text)]">
          {attachments.error}
          <button type="button" onClick={attachments.clear} className="underline">
            {t('Close')}
          </button>
        </p>
      ) : null}
    </div>
  )
}
