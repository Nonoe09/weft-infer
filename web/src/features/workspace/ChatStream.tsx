import { useEffect, useRef } from 'react'

import { useStore } from '../../stores/createStore'
import { chat, chatStore } from '../../stores/chat'
import { telemetryStore } from '../../stores/telemetry'
import { MessageBubble } from './MessageBubble'

export function ChatStream() {
  const { sessions, activeId, streamingId } = useStore(chatStore)
  const telemetry = useStore(telemetryStore)
  const session = sessions.find((s) => s.id === activeId)
  const bottom = useRef<HTMLDivElement>(null)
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

  return (
    <div className="scroll-y min-h-0 flex-1">
      <div className="mx-auto flex w-full max-w-[760px] flex-col gap-4 px-4 py-4">
        {messages.length === 0 ? (
          <p className="py-10 text-center text-[13px] text-[var(--text-tertiary)]">
            Ask anything. Parameters live on the left; the receipt under each reply is measured
            by the engine.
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
    </div>
  )
}
