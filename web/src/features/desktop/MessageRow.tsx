// One persisted desktop transcript row, extracted from DesktopChat to stay in budget.
import { Check, Copy, Pencil, Trash2 } from 'lucide-react'
import { useState } from 'react'
import type { AgentMessage, ToolView, TurnState } from '../../api/desktop'
import { Button } from '../../components/controls'
import { Markdown } from '../../components/Markdown'
import { useI18n } from '../../i18n'
import { copyText } from '../../lib/clipboard'
import { isImeComposing, markCompositionEnd } from '../../lib/ime'
import { continueTurn } from '../../stores/agent'
import { ToolTimeline } from '../agent/ToolTimeline'
import { MessageAttachments } from './MediaArtifacts'
import { AssistantActions } from './MessageActions'
import { Reasoning } from './Reasoning'

function hitLength(stats: string): boolean {
  try {
    return (JSON.parse(stats) as { finish_reason?: string }).finish_reason === 'length'
  } catch {
    return false
  }
}

export function MessageRow({
  message,
  tools,
  turnState,
  reverting,
  busy,
  canRegenerate,
  onRegenerate,
  onRevert,
  onEditResend,
  onDelete,
}: {
  message: AgentMessage
  tools: ToolView[]
  turnState: TurnState | undefined
  reverting: boolean
  busy: boolean
  canRegenerate: boolean
  onRegenerate: () => void
  onRevert: () => void
  onEditResend: (message: AgentMessage, text: string) => void
  onDelete: (message: AgentMessage) => void
}) {
  const { t } = useI18n()
  const [copied, setCopied] = useState(false)
  const [editing, setEditing] = useState(false)
  const [draft, setDraft] = useState(message.content)

  if (message.role === 'user') {
    const confirm = (): void => {
      const text = draft.trim()
      if (!text || busy) return
      setEditing(false)
      onEditResend(message, text)
    }
    return (
      <div className="group flex flex-col items-end gap-1.5">
        {editing ? (
          <div className="flex w-full max-w-[min(680px,100%)] flex-col gap-1.5 rounded-[var(--radius-md)] border border-[var(--border-strong)] bg-[var(--bg-elevated)] p-2">
            <textarea
              autoFocus
              aria-label={t('Edit message')}
              value={draft}
              rows={3}
              onChange={(event) => setDraft(event.target.value)}
              onCompositionEnd={markCompositionEnd}
              onKeyDown={(event) => {
                if (isImeComposing(event)) return
                if (event.key === 'Enter' && !event.shiftKey) {
                  event.preventDefault()
                  confirm()
                } else if (event.key === 'Escape') {
                  event.preventDefault()
                  event.stopPropagation()
                  setDraft(message.content)
                  setEditing(false)
                }
              }}
              className="scroll-y w-full resize-y rounded-[var(--radius-sm)] border border-[var(--border-subtle)] bg-[var(--bg-surface)] px-2 py-1.5 text-[12px] leading-relaxed outline-none focus:border-[var(--border-strong)]"
            />
            <div className="flex justify-end gap-1.5">
              <Button
                variant="ghost"
                onClick={() => {
                  setDraft(message.content)
                  setEditing(false)
                }}
              >
                {t('Cancel')}
              </Button>
              <Button variant="primary" disabled={busy || draft.trim().length === 0} onClick={confirm}>
                {t('Edit and resend')}
              </Button>
            </div>
          </div>
        ) : (
          <div className="loom-user">{message.content}</div>
        )}
        <MessageAttachments items={message.attachments ?? []} />
        {!editing ? (
          <div className="flex items-center gap-0.5 opacity-0 transition-opacity group-hover:opacity-100 focus-within:opacity-100">
            <button
              type="button"
              className="msg-action"
              title={t('Copy')}
              onClick={() => {
                void copyText(message.content).then((ok) => {
                  if (!ok) return
                  setCopied(true)
                  window.setTimeout(() => setCopied(false), 1200)
                })
              }}
            >
              {copied ? <Check size={11} strokeWidth={1.6} /> : <Copy size={11} strokeWidth={1.6} />}
              {copied ? t('Copied') : t('Copy')}
            </button>
            <button
              type="button"
              className="msg-action"
              disabled={busy}
              title={t('Edit and resend')}
              onClick={() => {
                setDraft(message.content)
                setEditing(true)
              }}
            >
              <Pencil size={11} strokeWidth={1.6} />
              {t('Edit and resend')}
            </button>
            <button
              type="button"
              className="msg-action"
              disabled={busy}
              title={t('Delete message')}
              onClick={() => onDelete(message)}
            >
              <Trash2 size={11} strokeWidth={1.6} />
              {t('Delete')}
            </button>
          </div>
        ) : null}
      </div>
    )
  }
  return (
    <div className="loom-assistant">
      {message.reasoning_content || tools.length > 0 ? (
        <div className="loom-thread">
          {message.reasoning_content ? (
            <div className="loom-node">
              <Reasoning text={message.reasoning_content} live={false} turnId={message.turn_id} />
            </div>
          ) : null}
          <ToolTimeline tools={tools} />
        </div>
      ) : null}
      {message.content ? <Markdown text={message.content} /> : null}
      {hitLength(message.stats_json) ? (
        <div>
          <Button
            variant="secondary"
            data-testid="continue-generation"
            disabled={busy}
            onClick={() => void continueTurn()}
          >
            {t('Continue generation')}
          </Button>
        </div>
      ) : null}
      <MessageAttachments items={message.attachments ?? []} />
      <AssistantActions
        markdown={message.content}
        canRegenerate={canRegenerate && !busy}
        onRegenerate={onRegenerate}
        turnId={message.turn_id || undefined}
        reverted={turnState?.reverted ?? false}
        reverting={reverting}
        onRevert={message.turn_id ? onRevert : undefined}
      />
    </div>
  )
}
