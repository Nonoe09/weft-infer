// Composer for the desktop agent. Enter sends, Shift+Enter is a newline, and the send
// button becomes Stop while a turn is in flight. Binding a folder is optional: without one
// the session is pure chat, so the composer must never be the reason a message cannot go out.

import { Send, Square } from 'lucide-react'
import { useState } from 'react'

import { useStore } from '../../stores/createStore'
import { abortTurn, sendPrompt, useAgent } from '../../stores/agent'
import { desktopStore } from '../../stores/desktop'

export function DesktopComposer() {
  const { session } = useStore(desktopStore)
  const { running, status } = useAgent()
  const [text, setText] = useState('')
  const ready = Boolean(session)
  const bound = Boolean(session?.workspace_root)
  const disabled = !ready || running

  const submit = (): void => {
    if (disabled || text.trim().length === 0) return
    const value = text
    setText('')
    void sendPrompt(value)
  }

  const placeholder = !ready
    ? 'Open or create a session to start'
    : running
      ? 'Agent is working… (Stop to abort)'
      : bound
        ? 'Describe the task. Enter to send, Shift+Enter for a newline'
        : 'Ask anything. Bind a folder when you want file and shell tools'

  return (
    <div className="flex-none border-t border-[var(--border-subtle)] bg-[var(--bg-surface)]">
      <div className="mx-auto w-full max-w-[820px] px-3 py-2.5 sm:px-4 sm:py-3">
        <div className="flex items-end gap-2 rounded-[var(--radius-md)] border border-[var(--border-subtle)] bg-[var(--bg-elevated)] p-2 focus-within:border-[var(--border-strong)]">
          <textarea
            value={text}
            rows={1}
            aria-label="Message the agent"
            placeholder={placeholder}
            disabled={!ready}
            onChange={(event) => setText(event.target.value)}
            onKeyDown={(event) => {
              // Enter during an IME composition commits the candidate, it does not send.
              if (event.nativeEvent.isComposing || event.keyCode === 229) return
              if (event.key === 'Enter' && !event.shiftKey) {
                event.preventDefault()
                submit()
              }
            }}
            className="scroll-y max-h-[200px] min-h-[28px] flex-1 resize-none bg-transparent px-1 py-1 text-[13px] leading-relaxed outline-none placeholder:text-[var(--text-tertiary)] disabled:opacity-60"
          />
          {running ? (
            <button
              type="button"
              onClick={() => void abortTurn()}
              aria-label="Stop the agent"
              title="Stop the agent"
              className="inline-flex h-7 items-center gap-1.5 rounded-[var(--radius-sm)] bg-[var(--error)] px-2.5 text-[12px] font-medium text-[var(--text-inverse)]"
            >
              <Square size={12} strokeWidth={2} />
              Stop
            </button>
          ) : (
            <button
              type="button"
              onClick={submit}
              disabled={!ready || text.trim().length === 0}
              aria-label="Send prompt"
              title={bound ? 'Send prompt' : 'Send prompt (pure chat: no file access)'}
              className="inline-flex h-7 items-center gap-1.5 rounded-[var(--radius-sm)] bg-[var(--accent)] px-2.5 text-[12px] font-medium text-[var(--text-inverse)] disabled:cursor-not-allowed disabled:opacity-40"
            >
              <Send size={12} strokeWidth={2} />
              Send
            </button>
          )}
        </div>
        <p className="mt-1 flex items-center gap-2 px-1 text-[10px] text-[var(--text-tertiary)]">
          <span className="font-mono">{session?.model || 'auto model'}</span>
          <span>·</span>
          <span>{session?.permission_mode.replace('_', '-') ?? 'ask'}</span>
          {status && status !== 'running' ? (
            <>
              <span>·</span>
              <span>{status}</span>
            </>
          ) : null}
          <span className="ml-auto">
            {bound ? 'snapshots + audit are on' : 'pure chat · no file access'}
          </span>
        </p>
      </div>
    </div>
  )
}
