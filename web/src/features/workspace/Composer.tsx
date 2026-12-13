import { Send, Square } from 'lucide-react'
import { useState } from 'react'

import { useStore } from '../../stores/createStore'
import { chat, chatStore } from '../../stores/chat'
import { telemetryStore } from '../../stores/telemetry'

export function Composer() {
  const { streamingId, sessions, activeId } = useStore(chatStore)
  const telemetry = useStore(telemetryStore)
  const [text, setText] = useState('')
  const streaming = streamingId.length > 0
  const loaded = telemetry.data?.state.loaded === true
  const model = telemetry.data?.model ?? ''
  const session = sessions.find((s) => s.id === activeId)
  const priority = session?.params.priority ?? 'agent'

  const submit = (): void => {
    if (streaming || !loaded) return
    const value = text
    setText('')
    void chat.send(value, model)
  }

  return (
    <div className="flex-none border-t border-[var(--border-subtle)] bg-[var(--bg-surface)]">
      <div className="mx-auto w-full max-w-[760px] px-3 py-2.5 sm:px-4 sm:py-3">
        <div className="flex items-end gap-2 rounded-[var(--radius-md)] border border-[var(--border-subtle)] bg-[var(--bg-elevated)] p-2 focus-within:border-[var(--border-strong)]">
          <textarea
            value={text}
            rows={1}
            aria-label="Message the model"
            placeholder={loaded ? 'Message the model…  (Enter to send, Shift+Enter for newline)' : 'Load a model to start'}
            disabled={!loaded}
            onChange={(event) => setText(event.target.value)}
            onKeyDown={(event) => {
              if (event.key === 'Enter' && !event.shiftKey) {
                event.preventDefault()
                submit()
              }
            }}
            className="scroll-y max-h-[180px] min-h-[28px] flex-1 resize-none bg-transparent px-1 py-1 text-[13px] leading-relaxed outline-none placeholder:text-[var(--text-tertiary)] disabled:opacity-60"
          />
          {streaming ? (
            <button
              type="button"
              onClick={() => chat.stop()}
              aria-label="Stop generating"
              title="Stop generating"
              className="inline-flex h-7 items-center gap-1.5 rounded-[var(--radius-sm)] bg-[var(--error)] px-2.5 text-[12px] font-medium text-[var(--text-inverse)]"
            >
              <Square size={12} strokeWidth={2} />
              Stop
            </button>
          ) : (
            <button
              type="button"
              onClick={submit}
              disabled={!loaded || text.trim().length === 0}
              aria-label="Send message"
              className="inline-flex h-7 items-center gap-1.5 rounded-[var(--radius-sm)] bg-[var(--accent)] px-2.5 text-[12px] font-medium text-[var(--text-inverse)] disabled:opacity-30"
            >
              <Send size={12} strokeWidth={1.5} />
              Send
            </button>
          )}
        </div>
        <div className="mt-1 flex items-center justify-between gap-2 text-[10px] text-[var(--text-tertiary)]">
          <span className="min-w-0 truncate">
            {loaded ? `${model} · priority ${priority}` : 'engine idle'}
          </span>
          <span className="tnum flex-none">{text.length} chars</span>
        </div>
      </div>
    </div>
  )
}
