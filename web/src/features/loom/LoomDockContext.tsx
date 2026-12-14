// Context shelf inside the dock: bound folder, pending images and their errors.
import { FolderOpen, X } from 'lucide-react'

import type { DesktopSession } from '../../api/desktop'
import { useI18n } from '../../i18n'
import type { AttachmentIntake } from '../desktop/useAttachments'
import { AttachmentStrip } from '../desktop/AttachmentStrip'

function folderName(root: string): string {
  const parts = root.split(/[\\/]/).filter(Boolean)
  return parts[parts.length - 1] ?? root
}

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
          <span className="loom-chip py-1">
            <FolderOpen size={10} />
            <span className="max-w-[180px] truncate">{folderName(session?.workspace_root ?? '')}</span>
            {entries > 0 ? <span className="tnum text-[var(--text-tertiary)]">{entries}</span> : null}
            <button
              type="button"
              onClick={onUnbind}
              aria-label={t('Unbind workspace')}
              title={t('Unbind the folder and continue in pure chat')}
              className="ml-0.5 inline-flex h-4 w-4 items-center justify-center rounded-full text-[var(--text-tertiary)] hover:text-[var(--text-primary)]"
            >
              <X size={9} />
            </button>
          </span>
        ) : null}
        {attachments.items.length > 0 ? (
          <AttachmentStrip items={attachments.items} onRemove={attachments.remove} />
        ) : null}
      </div>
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
