// Hover action row under an assistant reply: copy raw Markdown, regenerate or revert.
import { Check, Copy, RefreshCw, RotateCcw } from 'lucide-react'
import { useState } from 'react'

import { useI18n } from '../../i18n'
import { copyText } from '../../lib/clipboard'

export function AssistantActions({
  markdown,
  canRegenerate,
  regenerating = false,
  onRegenerate,
  turnId,
  reverted = false,
  reverting = false,
  onRevert,
}: {
  markdown: string
  canRegenerate: boolean
  regenerating?: boolean
  onRegenerate: () => void
  turnId?: string
  reverted?: boolean
  reverting?: boolean
  onRevert?: () => void
}) {
  const { t } = useI18n()
  const [copied, setCopied] = useState(false)
  const show = canRegenerate || Boolean(turnId && onRevert)
  if (!show && !markdown) return null
  return (
    <div className="msg-actions">
      {markdown ? (
        <button
          type="button"
          className="msg-action"
          title={copied ? t('Copied') : t('Copy Markdown')}
          onClick={() => {
            void copyText(markdown).then((ok) => {
              if (!ok) return
              setCopied(true)
              window.setTimeout(() => setCopied(false), 1300)
            })
          }}
        >
          {copied ? <Check size={11} strokeWidth={1.6} /> : <Copy size={11} strokeWidth={1.6} />}
          {copied ? t('Copied') : t('Copy Markdown')}
        </button>
      ) : null}
      {canRegenerate ? (
        <button
          type="button"
          className="msg-action"
          disabled={regenerating}
          title={t('Discard the last answer and ask again')}
          onClick={onRegenerate}
        >
          <RefreshCw size={11} strokeWidth={1.6} />
          {t('Regenerate')}
        </button>
      ) : null}
      {turnId && onRevert ? (
        <button
          type="button"
          className="msg-action"
          disabled={reverted || reverting}
          title={reverted ? t('This turn has already been reverted') : t('Restore files changed by turn {id}', { id: turnId.slice(-6) })}
          onClick={onRevert}
        >
          <RotateCcw size={11} strokeWidth={1.6} />
          {reverted ? t('Reverted') : reverting ? t('reverting…') : t('Revert turn')}
        </button>
      ) : null}
    </div>
  )
}
