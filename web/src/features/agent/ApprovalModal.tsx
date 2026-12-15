// Approval gate for write/shell tools. Escape rejects, as the spec requires; the trust
// checkbox turns a repeated build/test command into a session-level allow-list entry.

import { ShieldAlert } from 'lucide-react'
import { useEffect, useState } from 'react'

import type { ApprovalRequest } from '../../api/desktop'
import { Badge, Button } from '../../components/controls'
import { Modal } from '../../components/Modal'
import { useI18n } from '../../i18n'
import { resolveApproval } from '../../stores/agent'
import { DiffView } from './DiffView'

/** `cargo test --all` -> `cargo test`: enough to trust a workflow, not the whole shell. */
export function trustPrefix(command: string): string {
  const parts = command.trim().split(/\s+/).filter(Boolean)
  if (parts.length === 0) return ''
  return parts.slice(0, Math.min(2, parts.length)).join(' ')
}

export function ApprovalModal({ request }: { request: ApprovalRequest | null }) {
  const { t } = useI18n()
  const [trust, setTrust] = useState(false)

  useEffect(() => {
    setTrust(false)
  }, [request?.id])

  if (!request) return null
  const reject = (): void => {
    void resolveApproval(false)
  }
  const approve = (): void => {
    const prefix = trust ? trustPrefix(request.command) : undefined
    void resolveApproval(true, prefix)
  }
  const prefix = trustPrefix(request.command)

  return (
    <Modal
      open
      title={t('Approve {tool}?', { tool: request.tool_name })}
      onClose={reject}
      width={620}
      footer={
        <>
          <Button variant="ghost" onClick={reject}>
            {t('Reject')}
          </Button>
          <Button variant="primary" onClick={approve}>
            {t('Approve')}
          </Button>
        </>
      }
    >
      <div className="space-y-2.5">
        <div className="flex items-center gap-2">
          <ShieldAlert size={14} strokeWidth={1.5} className="text-[var(--approx)]" />
          <span className="text-[12px] text-[var(--text-secondary)]">
            {t('The agent wants to run a mutating tool in this workspace.')}
          </span>
          <Badge tone="approx">{request.tool_name}</Badge>
        </div>

        {request.path ? (
          <div className="rounded-[var(--radius-sm)] border border-[var(--border-subtle)] bg-[var(--bg-elevated)] px-2 py-1 font-mono text-[11px] break-all text-[var(--text-primary)]">
            {request.path}
          </div>
        ) : null}

        {request.command ? (
          <pre className="scroll-y max-h-[200px] overflow-x-auto rounded-[var(--radius-sm)] border border-[var(--border-strong)] bg-[var(--bg-canvas)] px-2 py-1.5 font-mono text-[11px] whitespace-pre-wrap break-words text-[var(--text-primary)]">
            {request.command}
          </pre>
        ) : null}

        {request.diff ? (
          <DiffView diff={request.diff} added={request.added} removed={request.removed} maxHeight={280} />
        ) : null}

        {request.trustable && prefix.length > 0 ? (
          <label className="flex items-start gap-2 text-[11px] text-[var(--text-secondary)]">
            <input
              type="checkbox"
              checked={trust}
              onChange={(event) => setTrust(event.target.checked)}
              className="mt-0.5 accent-[var(--chart-1)]"
            />
            <span>
              {t('Trust {prefix} for the rest of this session', { prefix })}
            </span>
          </label>
        ) : null}

        <p className="text-[10px] text-[var(--text-tertiary)]">
          {t('Escape rejects. Every call is written to the audit log either way.')}
        </p>
      </div>
    </Modal>
  )
}
