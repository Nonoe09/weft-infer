import { Download, FileJson, MessageSquarePlus, Search, Settings2, Trash2, X } from 'lucide-react'
import { useMemo, useState } from 'react'

import { Badge, Button, TextInput } from '../../components/controls'
import { useStore } from '../../stores/createStore'
import { chat, chatStore } from '../../stores/chat'
import { downloadText, sessionJson, sessionMarkdown } from '../../lib/export'
import { fmtRelative } from '../../lib/format'
import { SessionParams } from './SessionParams'

export function SessionRail({
  drawer = false,
  onClose,
}: {
  drawer?: boolean
  onClose?: () => void
}) {
  const { sessions, activeId, streamingId } = useStore(chatStore)
  const [query, setQuery] = useState('')
  const [showParams, setShowParams] = useState(false)
  const [renaming, setRenaming] = useState<string | null>(null)

  const filtered = useMemo(() => {
    const needle = query.trim().toLowerCase()
    return needle.length === 0
      ? sessions
      : sessions.filter((s) => s.title.toLowerCase().includes(needle))
  }, [sessions, query])

  const exportActive = (kind: 'md' | 'json'): void => {
    const session = sessions.find((entry) => entry.id === activeId)
    if (!session) return
    const name = `${session.title.slice(0, 40) || 'session'}.${kind}`
    if (kind === 'md') downloadText(name, 'text/markdown', sessionMarkdown(session))
    else downloadText(name, 'application/json', sessionJson(session))
  }

  return (
    <div
      className={`flex h-full flex-col border-r border-[var(--border-subtle)] bg-[var(--bg-surface)] ${
        drawer ? 'w-full' : 'w-[240px] flex-none'
      }`}
    >
      <div className="flex flex-none items-center gap-1.5 border-b border-[var(--border-subtle)] p-2">
        <div className="relative min-w-0 flex-1">
          <Search
            size={12}
            strokeWidth={1.5}
            className="pointer-events-none absolute top-1/2 left-2 -translate-y-1/2 text-[var(--text-tertiary)]"
          />
          <TextInput
            className="pl-6"
            aria-label="Search sessions"
            placeholder="Search sessions"
            value={query}
            onChange={(event) => setQuery(event.target.value)}
          />
        </div>
        <Button
          variant="secondary"
          onClick={() => chat.newSession()}
          title="New session"
          aria-label="New session"
          icon={<MessageSquarePlus size={13} strokeWidth={1.5} />}
        />
        {drawer ? (
          <Button
            variant="ghost"
            onClick={onClose}
            title="Close sessions (Esc)"
            aria-label="Close sessions"
            icon={<X size={14} strokeWidth={1.5} />}
          />
        ) : null}
      </div>

      <ul className="scroll-y min-h-0 flex-1 px-1 py-1" aria-label="Sessions">
        {filtered.length === 0 ? (
          <li className="px-2 py-3 text-[11px] text-[var(--text-tertiary)]">No matching sessions.</li>
        ) : null}
        {filtered.map((session) => {
          const active = session.id === activeId
          const streaming = session.messages.some((m) => m.id === streamingId)
          return (
            <li key={session.id}>
              <div
                className={`group flex items-center gap-1 rounded-[var(--radius-sm)] px-1.5 py-1.5 ${
                  active ? 'bg-[var(--bg-elevated)]' : 'hover:bg-[var(--bg-hover)]'
                }`}
              >
                <button
                  type="button"
                  onClick={() => chat.select(session.id)}
                  onDoubleClick={() => setRenaming(session.id)}
                  title={session.title}
                  className="min-w-0 flex-1 text-left"
                >
                  {renaming === session.id ? (
                    <TextInput
                      autoFocus
                      aria-label="Rename session"
                      defaultValue={session.title}
                      onBlur={(event) => {
                        chat.rename(session.id, event.target.value)
                        setRenaming(null)
                      }}
                      onKeyDown={(event) => {
                        if (event.key === 'Enter') {
                          chat.rename(session.id, event.currentTarget.value)
                          setRenaming(null)
                        } else if (event.key === 'Escape') {
                          event.preventDefault()
                          setRenaming(null)
                        }
                      }}
                    />
                  ) : (
                    <>
                      <p className="truncate text-[12px] text-[var(--text-primary)]">
                        {session.title}
                      </p>
                      <p className="truncate text-[10px] text-[var(--text-tertiary)]">
                        {session.messages.filter((m) => m.role === 'user').length} turns ·{' '}
                        {fmtRelative(session.updatedAt)}
                      </p>
                    </>
                  )}
                </button>
                {streaming ? <Badge tone="accent">live</Badge> : null}
                <button
                  type="button"
                  aria-label="Delete session"
                  title="Delete session"
                  onClick={() => chat.remove(session.id)}
                  className="p-0.5 text-[var(--text-tertiary)] opacity-40 transition-opacity hover:text-[var(--error)] focus-visible:opacity-100 group-hover:opacity-100"
                >
                  <Trash2 size={12} strokeWidth={1.5} />
                </button>
              </div>
            </li>
          )
        })}
      </ul>

      <div className="flex flex-none items-center gap-1 border-t border-[var(--border-subtle)] px-2 py-1.5">
        <span className="mr-auto text-[10px] tracking-[0.06em] uppercase text-[var(--text-tertiary)]">
          export
        </span>
        <button
          type="button"
          title="Export as Markdown"
          aria-label="Export as Markdown"
          onClick={() => exportActive('md')}
          className="rounded-[4px] p-1 text-[var(--text-tertiary)] hover:bg-[var(--bg-hover)] hover:text-[var(--text-primary)]"
        >
          <Download size={12} strokeWidth={1.5} />
        </button>
        <button
          type="button"
          title="Export as JSON"
          aria-label="Export as JSON"
          onClick={() => exportActive('json')}
          className="rounded-[4px] p-1 text-[var(--text-tertiary)] hover:bg-[var(--bg-hover)] hover:text-[var(--text-primary)]"
        >
          <FileJson size={12} strokeWidth={1.5} />
        </button>
      </div>

      <div className="flex-none border-t border-[var(--border-subtle)]">
        <button
          type="button"
          onClick={() => setShowParams((value) => !value)}
          aria-expanded={showParams}
          className="flex h-8 w-full items-center gap-2 px-3 text-[11px] tracking-[0.06em] uppercase text-[var(--text-tertiary)] hover:text-[var(--text-primary)]"
        >
          <Settings2 size={13} strokeWidth={1.5} />
          Parameters
        </button>
        {showParams ? <SessionParams /> : null}
      </div>
    </div>
  )
}
