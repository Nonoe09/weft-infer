import { ChevronRight, RefreshCw, Wrench } from 'lucide-react'
import { useEffect, useState } from 'react'

import type { ChatMessage } from '../../api/types'
import { Markdown } from '../../components/Markdown'
import { useI18n } from '../../i18n'
import { fmtMs, fmtNum } from '../../lib/format'

function prettyJson(raw: string): string {
  try {
    return JSON.stringify(JSON.parse(raw) as unknown, null, 2)
  } catch {
    return raw
  }
}

function ReasoningCard({ text, streaming }: { text: string; streaming: boolean }) {
  const { t } = useI18n()
  const [open, setOpen] = useState(true)
  useEffect(() => {
    if (!streaming) setOpen(false)
  }, [streaming])
  return (
    <div className="mb-2 rounded-[var(--radius-md)] bg-[var(--bg-wash)]">
      <button
        type="button"
        onClick={() => setOpen((value) => !value)}
        className="flex h-7 w-full items-center gap-1.5 px-2.5 text-[11px] text-[var(--text-secondary)]"
        aria-expanded={open}
      >
        <ChevronRight
          size={12}
          strokeWidth={1.5}
          className="transition-transform"
          style={{ transform: open ? 'rotate(90deg)' : 'none' }}
        />
        {t('reasoning')}
        {streaming ? <span className="pulse-dot ml-1 h-1 w-1 rounded-full bg-[var(--chart-1)]" /> : null}
      </button>
      {open ? (
        <pre className="scroll-y max-h-[220px] whitespace-pre-wrap px-2.5 py-2 font-mono text-[11px] leading-relaxed break-words text-[var(--text-secondary)]">
          {text}
        </pre>
      ) : null}
    </div>
  )
}

export function MessageBubble({
  message,
  streaming,
  isLast,
  onRegenerate,
}: {
  message: ChatMessage
  streaming: boolean
  isLast: boolean
  onRegenerate: () => void
}) {
  const { t } = useI18n()
  if (message.role === 'user') {
    return (
      <div className="flex justify-end">
        <div className="max-w-[86%] rounded-[var(--radius-md)] border border-[var(--border-subtle)] bg-[var(--bg-elevated)] px-3 py-2 text-[13px] leading-relaxed whitespace-pre-wrap [overflow-wrap:anywhere] break-words">
          {message.content}
        </div>
      </div>
    )
  }

  const empty = !message.content && message.toolCalls.length === 0
  return (
    <div className="flex min-w-0 flex-col gap-1">
      {message.reasoning ? <ReasoningCard text={message.reasoning} streaming={streaming} /> : null}

      {message.toolCalls.map((call) => (
        <div
          key={call.id}
          className="min-w-0 overflow-hidden rounded-[var(--radius-sm)] border border-[var(--border-strong)] bg-[var(--bg-canvas)]"
        >
          <div className="flex items-center gap-1.5 border-b border-[var(--border-subtle)] px-2 py-1 text-[11px]">
            <Wrench size={12} strokeWidth={1.5} className="text-[var(--chart-2)]" />
            <span className="font-mono text-[var(--text-primary)]">{call.name || 'tool_call'}</span>
          </div>
          <pre className="scroll-y max-h-[240px] overflow-x-auto whitespace-pre-wrap px-2 py-1.5 font-mono text-[11px] break-words text-[var(--text-secondary)]">
            {prettyJson(call.arguments)}
          </pre>
        </div>
      ))}

      {message.content ? (
        <div className={streaming ? 'caret min-w-0' : 'min-w-0'}>
          <Markdown text={message.content} />
        </div>
      ) : null}

      {message.error ? (
        <p className="rounded-[var(--radius-sm)] border border-[var(--error)] px-2 py-1 text-[11px] text-[var(--error-text)]">
          {message.error}
        </p>
      ) : null}

      {empty && streaming ? (
        <p className="text-[12px] text-[var(--text-tertiary)]">{t('waiting for the first token…')}</p>
      ) : null}

      {!streaming && (message.content || message.toolCalls.length > 0 || message.stopped) ? (
        <div className="mt-1 flex flex-wrap items-center gap-x-3 gap-y-1 text-[10px] text-[var(--text-tertiary)]">
          {message.receipt ? (
            <>
              <span className="tnum" title={t('server-measured time to first token')}>
                TTFT {fmtMs(message.receipt.ttft_ms)}
              </span>
              <span className="tnum" title={t('server-measured decode speed')}>
                {fmtNum(message.receipt.tok_s)} tok/s
              </span>
              <span className="tnum" title={t('prompt tokens served from the radix cache')}>
                radix {message.receipt.radix_reused}
              </span>
              <span
                className={
                  message.receipt.fidelity === 'approx'
                    ? 'text-[var(--approx)]'
                    : 'text-[var(--exact)]'
                }
              >
                {message.receipt.fidelity}
              </span>
            </>
          ) : null}
          {message.stopped ? <span>{t('stopped')}</span> : null}
          {isLast ? (
            <button
              type="button"
              onClick={onRegenerate}
              className="ml-auto inline-flex items-center gap-1 text-[10px] text-[var(--text-secondary)] hover:text-[var(--text-primary)]"
            >
              <RefreshCw size={11} strokeWidth={1.5} />
              {t('regenerate')}
            </button>
          ) : null}
        </div>
      ) : null}
    </div>
  )
}
