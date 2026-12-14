// Clicking the bound workspace chip opens a compact popover with real top-level files,
// loaded WEFT.md / workspace skills and this session's modified files with one-click revert.
import { useCallback, useEffect, useRef, useState } from 'react'
import { File, Folder, FolderOpen, RotateCcw, X } from 'lucide-react'

import { desktop, type ModifiedFileView, type WorkspaceDetails } from '../../api/desktop'
import { FixedPopover } from '../../components/FixedPopover'
import { Badge, Button } from '../../components/controls'
import { useI18n } from '../../i18n'
import { fmtBytes } from '../../lib/format'
import { refreshWorkspace } from '../../stores/desktop'
import { ui } from '../../stores/ui'

function folderName(root: string): string {
  const parts = root.split(/[\\/]/).filter(Boolean)
  return parts[parts.length - 1] ?? root
}

function describe(error: unknown): string {
  return error instanceof Error ? error.message : String(error)
}

export function WorkspaceChip({
  root,
  entries,
  sessionId,
  onUnbind,
}: {
  root: string
  entries: number
  sessionId: string
  onUnbind: () => void
}) {
  const { t } = useI18n()
  const [open, setOpen] = useState(false)
  const [details, setDetails] = useState<WorkspaceDetails | null>(null)
  const [error, setError] = useState('')
  const [reverting, setReverting] = useState('')
  const anchor = useRef<HTMLButtonElement>(null)

  const refresh = useCallback(async (): Promise<void> => {
    if (!sessionId || !root) return
    try {
      setDetails(await desktop.workspace.details(sessionId))
      setError('')
    } catch (err) {
      setError(describe(err))
    }
  }, [sessionId, root])

  useEffect(() => {
    if (!open) return
    void refresh()
  }, [open, refresh, entries])

  const revert = async (item: ModifiedFileView): Promise<void> => {
    if (reverting) return
    setReverting(item.path)
    try {
      const report = await desktop.agent.revert(sessionId, item.turn_id, false)
      if (report.conflicts.length > 0) {
        ui.toast(t('Revert blocked by newer changes'), 'error')
      } else if (report.failed.length > 0) {
        ui.toast(t('Revert failed for {n} file(s)', { n: report.failed.length }), 'error')
      } else {
        ui.toast(
          t('Reverted {n} file(s)', { n: report.restored.length + report.deleted.length }),
          'success',
        )
      }
      await refresh()
      await refreshWorkspace()
    } catch (err) {
      ui.toast(describe(err), 'error')
    } finally {
      setReverting('')
    }
  }

  return (
    <span className="loom-chip py-1">
      <button
        ref={anchor}
        type="button"
        className="inline-flex min-w-0 items-center gap-1.5 bg-transparent text-left"
        aria-label={t('Workspace files')}
        aria-expanded={open}
        onClick={() => setOpen((value) => !value)}
      >
        <FolderOpen size={10} />
        <span className="max-w-[180px] truncate">{folderName(root)}</span>
        {entries > 0 ? <span className="tnum text-[var(--text-tertiary)]">{entries}</span> : null}
      </button>
      <button
        type="button"
        onClick={onUnbind}
        aria-label={t('Unbind workspace')}
        title={t('Unbind the folder and continue in pure chat')}
        className="ml-0.5 inline-flex h-4 w-4 flex-none items-center justify-center rounded-full text-[var(--text-tertiary)] hover:text-[var(--text-primary)]"
      >
        <X size={9} />
      </button>
      <FixedPopover
        open={open}
        anchor={anchor}
        onClose={() => setOpen(false)}
        width={350}
        align="left"
        prefer="top"
        label={t('Workspace files')}
        className="loom-ws-pop"
      >
        <div className="loom-popover-section">
          <div className="flex min-w-0 items-center justify-between gap-2">
            <p className="min-w-0 truncate text-[11px] font-medium text-[var(--text-primary)]">
              {t('Workspace files')}
            </p>
            <span className="tnum flex-none text-[10px] text-[var(--text-tertiary)]">
              {details ? t('{n} entries', { n: details.total_entries }) : '…'}
            </span>
          </div>
          <p className="mt-0.5 truncate font-mono text-[10px] text-[var(--text-tertiary)]" title={root}>
            {root}
          </p>
          {error ? <p className="mt-2 text-[11px] text-[var(--error-text)]">{error}</p> : null}
          <div className="scroll-y mt-2 max-h-[150px] space-y-0.5 pr-1">
            {(details?.entries ?? []).map((entry) => (
              <div
                key={entry.name}
                className="flex min-w-0 items-center justify-between gap-2 rounded-[var(--radius-sm)] px-1.5 py-1 text-[11px]"
              >
                <span className="flex min-w-0 items-center gap-1.5 text-[var(--text-secondary)]">
                  {entry.is_dir ? (
                    <Folder size={11} className="flex-none text-[var(--text-tertiary)]" />
                  ) : (
                    <File size={11} className="flex-none text-[var(--text-tertiary)]" />
                  )}
                  <span className="truncate">{entry.name}</span>
                </span>
                {!entry.is_dir ? (
                  <span className="tnum flex-none text-[10px] text-[var(--text-tertiary)]">
                    {fmtBytes(entry.size)}
                  </span>
                ) : null}
              </div>
            ))}
            {details && details.entries.length === 0 ? (
              <p className="px-1.5 py-1 text-[11px] text-[var(--text-tertiary)]">
                {t('No files at the workspace root')}
              </p>
            ) : null}
          </div>
        </div>

        <div className="loom-popover-section space-y-2 text-[11px]">
          <div className="flex items-center justify-between gap-2">
            <span className="text-[var(--text-secondary)]">{t('Workspace conventions')}</span>
            {details?.conventions ? (
              <Badge tone="exact">{details.conventions}</Badge>
            ) : (
              <span className="text-[10px] text-[var(--text-tertiary)]">{t('None loaded')}</span>
            )}
          </div>
          <div>
            <p className="mb-1 text-[10px] uppercase tracking-[0.1em] text-[var(--text-tertiary)]">
              {t('Workspace skills')}
            </p>
            {details && details.workspace_skills.length > 0 ? (
              <div className="flex flex-wrap gap-1">
                {details.workspace_skills.map((skill) => (
                  <span
                    key={skill.name}
                    title={skill.description}
                    className={`rounded-full px-2 py-0.5 text-[10px] ${
                      skill.enabled
                        ? 'bg-[var(--badge-accent-bg)] text-[var(--chart-1)]'
                        : 'bg-[var(--bg-wash)] text-[var(--text-tertiary)] line-through'
                    }`}
                  >
                    {skill.name}
                  </span>
                ))}
              </div>
            ) : (
              <p className="text-[10px] text-[var(--text-tertiary)]">{t('No workspace skills')}</p>
            )}
          </div>
        </div>

        <div className="loom-popover-section">
          <p className="mb-1.5 text-[10px] uppercase tracking-[0.1em] text-[var(--text-tertiary)]">
            {t('Modified in this session')}
          </p>
          {details && details.modified.length > 0 ? (
            <div className="space-y-1">
              {details.modified.map((item) => (
                <div key={`${item.turn_id}-${item.path}`} className="flex min-w-0 items-center gap-2">
                  <span className="min-w-0 flex-1 truncate font-mono text-[10px] text-[var(--text-secondary)]" title={item.path}>
                    {item.path}
                  </span>
                  {item.reverted ? (
                    <span className="flex-none text-[10px] text-[var(--text-tertiary)]">
                      {t('Reverted')}
                    </span>
                  ) : (
                    <Button
                      variant="ghost"
                      className="!h-6 !px-2 !text-[10px]"
                      disabled={reverting === item.path}
                      onClick={() => void revert(item)}
                      icon={<RotateCcw size={10} strokeWidth={1.6} />}
                    >
                      {reverting === item.path ? t('reverting…') : t('Revert')}
                    </Button>
                  )}
                </div>
              ))}
            </div>
          ) : (
            <p className="text-[10px] text-[var(--text-tertiary)]">
              {t('No files modified in this session')}
            </p>
          )}
        </div>
      </FixedPopover>
    </span>
  )
}
