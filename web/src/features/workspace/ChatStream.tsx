import { useEffect } from 'react'

import { BackToBottom } from '../../components/BackToBottom'
import { useStore } from '../../stores/createStore'
import { useI18n } from '../../i18n'
import { useAutoScroll } from '../../lib/useAutoScroll'
import { chat, chatStore } from '../../stores/chat'
import { telemetryStore } from '../../stores/telemetry'
import { MessageBubble } from './MessageBubble'

export function ChatStream() {
  const { sessions, activeId, streamingId } = useStore(chatStore)
  const telemetry = useStore(telemetryStore)
  const { t } = useI18n()
  const session = sessions.find((s) => s.id === activeId)
  const messages = session?.messages ?? []
  const textLength = messages.reduce((sum, item) => sum + item.content.length + item.reasoning.length, 0)
  const { scrollerRef, contentRef, showJump, scrollToBottom, resetToBottom } =
    useAutoScroll<HTMLDivElement>(activeId, `${messages.length}:${textLength}`)
  const lastUser = [...messages].reverse().find((message) => message.role === 'user')
  const lastUserId = lastUser?.id ?? ''

  useEffect(() => {
    if (lastUserId) resetToBottom()
  }, [lastUserId, resetToBottom])

  const model = telemetry.data?.model ?? ''

  return (
    <>
      <div ref={scrollerRef} className="loom-thread-scroll">
        <div ref={contentRef} className="mx-auto flex w-full max-w-[760px] min-w-0 flex-col gap-4">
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
        </div>
      </div>
      <BackToBottom
        visible={showJump}
        active={Boolean(streamingId)}
        onClick={() => scrollToBottom(true)}
      />
    </>
  )
}
