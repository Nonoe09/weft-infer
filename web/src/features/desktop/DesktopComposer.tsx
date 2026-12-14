// Composer for the desktop agent. Enter sends, Shift+Enter is a newline, and the send
// button becomes Stop while a turn is in flight. Binding a folder is optional: without one
// the session is pure chat, so the composer must never be the reason a message cannot go out.
//
// Images arrive three ways — the picker, a paste and a drop — and all three end in the same
// sandboxed store. In a browser tab there is no store, so the control simply disappears.

import { ImagePlus, Send, Square, X } from 'lucide-react'
import { useRef, useState, type ClipboardEvent, type DragEvent } from 'react'

import { useStore } from '../../stores/createStore'
import { abortTurn, sendPrompt, useAgent } from '../../stores/agent'
import { desktopStore } from '../../stores/desktop'
import { AttachmentStrip } from './AttachmentStrip'
import { clipboardImages, MAX_IMAGES, useAttachments } from './useAttachments'

export function DesktopComposer() {
  const { session } = useStore(desktopStore)
  const { running, status } = useAgent()
  const [text, setText] = useState('')
  const [dragging, setDragging] = useState(false)
  const picker = useRef<HTMLInputElement>(null)
  const attachments = useAttachments(session?.id)
  const ready = Boolean(session)
  const bound = Boolean(session?.workspace_root)
  const disabled = !ready || running
  const sendable = text.trim().length > 0 || attachments.items.length > 0

  const submit = (): void => {
    if (disabled || !sendable) return
    const value = text.trim().length > 0 ? text : 'Describe this image.'
    const picked = attachments.items
    setText('')
    attachments.clear()
    void sendPrompt(value, picked)
  }

  const onPaste = (event: ClipboardEvent<HTMLTextAreaElement>): void => {
    if (!attachments.canAttach) return
    const files = clipboardImages(event)
    if (files.length === 0) return
    // Only swallow the paste when there really was an image on the clipboard.
    event.preventDefault()
    void attachments.add(files)
  }

  const onDrop = (event: DragEvent<HTMLDivElement>): void => {
    event.preventDefault()
    setDragging(false)
    if (!attachments.canAttach) return
    const files = Array.from(event.dataTransfer.files)
    if (files.length > 0) void attachments.add(files)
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
        <AttachmentStrip items={attachments.items} onRemove={attachments.remove} />
        {attachments.error ? (
          <p className="mb-1 flex items-center gap-2 text-[10px] text-[var(--error-text)]">
            {attachments.error}
            <button
              type="button"
              onClick={attachments.clear}
              className="inline-flex items-center gap-0.5 text-[var(--text-tertiary)] hover:text-[var(--text-primary)]"
            >
              <X size={9} strokeWidth={2} /> dismiss
            </button>
          </p>
        ) : null}
        <div
          onDragOver={(event) => {
            if (!attachments.canAttach) return
            event.preventDefault()
            setDragging(true)
          }}
          onDragLeave={() => setDragging(false)}
          onDrop={onDrop}
          className={`flex items-end gap-2 rounded-[var(--radius-md)] border p-2 transition-colors ${
            dragging
              ? 'border-[var(--chart-1)] bg-[var(--bg-hover)]'
              : 'border-[var(--border-subtle)] bg-[var(--bg-elevated)] focus-within:border-[var(--border-strong)]'
          }`}
        >
          {attachments.canAttach ? (
            <>
              <button
                type="button"
                onClick={() => picker.current?.click()}
                disabled={!ready || attachments.busy || attachments.items.length >= MAX_IMAGES}
                aria-label="Attach an image"
                title="Attach an image (or paste / drop one)"
                className="mb-0.5 flex h-7 w-7 flex-none items-center justify-center rounded-[var(--radius-sm)] text-[var(--text-tertiary)] hover:bg-[var(--bg-hover)] hover:text-[var(--text-primary)] disabled:opacity-40"
              >
                <ImagePlus size={14} strokeWidth={1.5} />
              </button>
              <input
                ref={picker}
                type="file"
                accept="image/png,image/jpeg,image/webp,image/gif"
                multiple
                hidden
                onChange={(event) => {
                  const files = Array.from(event.target.files ?? [])
                  event.target.value = ''
                  if (files.length > 0) void attachments.add(files)
                }}
              />
            </>
          ) : null}
          <textarea
            value={text}
            rows={1}
            aria-label="Message the agent"
            placeholder={placeholder}
            disabled={!ready}
            onChange={(event) => setText(event.target.value)}
            onPaste={onPaste}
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
              disabled={!ready || !sendable}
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
