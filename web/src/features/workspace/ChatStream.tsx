import { ArrowDown } from 'lucide-react'
import { useEffect, useRef, useState } from 'react'

import { useStore } from '../../stores/createStore'
import { useI18n } from '../../i18n'
import { chat, chatStore } from '../../stores/chat'
import { telemetryStore } from '../../stores/telemetry'
import { MessageBubble } from './MessageBubble'

export function ChatStream() {
  const { sessions, activeId, streamingId } = useStore(chatStore)
  const telemetry = useStore(telemetryStore)
  const { t } = useI18n()
  const session = sessions.find((s) => s.id === activeId)
  const bottom = useRef<HTMLDivElement>(null)
  const scroller = useRef<HTMLDivElement>(null)
  const [showJump, setShowJump] = useState(false)
  const messages = session?.messages ?? []
  const lastId = messages[messages.length - 1]?.id ?? ''

  useEffect(() => {
    const node = bottom.current
    if (!node) return
    const container = node.parentElement
    if (!container) return
    const nearBottom =
      container.scrollHeight - container.scrollTop - container.clientHeight < 160
    if (nearBottom || streamingId.length > 0) {
      node.scrollIntoView({ block: 'end' })
    }
  }, [lastId, streamingId, messages.length])

  const model = telemetry.data?.model ?? ''

  const atBottom = (): boolean => {
    const node = scroller.current
    if (!node) return true
    return node.scrollHeight - node.scrollTop - node.clientHeight < 80
  }

  return (
    <div
      ref={scroller}
      className="scroll-y relative min-h-0 flex-1 pb-[150px]"
      onScroll={() => setShowJump(!atBottom())}
    >
      <div className="mx-auto flex w-full max-w-[760px] min-w-0 flex-col gap-4 px-3 py-4 sm:px-4">
        {messages.length === 0 ? (
          <p className="py-10 text-center text-[13px] text-[var(--text-tertiary)]">
            {t('Ask anything: this session is pure chat. Bind a folder to read, edit, and run code.')}
          </p>
        ) : null}
        {messages.map((message, index) => (
          <MessageBubble
            key={message.id}
            message={message}
            streaming={message.id === streamingId}
            isLast={index === messages.length - 1 && message.role === 'assistant'}
            onRegenerate={() => void chat.regenerate(model)}
          />
        ))}
        <div ref={bottom} />
      </div>
      {showJump ? (
        <button
          type="button"
          onClick={() => bottom.current?.scrollIntoView({ block: 'end', behavior: 'smooth' })}
          className="sticky bottom-3 left-1/2 z-10 flex h-7 -translate-x-1/2 items-center gap-1 rounded-full border border-[var(--border-strong)] bg-[var(--bg-elevated)] px-2.5 text-[11px] text-[var(--text-secondary)] shadow-[var(--shadow-overlay)]"
          aria-label={t('Jump to the latest message')}
        >
          <ArrowDown size={12} strokeWidth={1.5} />
          {t('Jump to latest')}
        </button>
      ) : null}
    </div>
  )
}
