// SQLite-backed session rail with keyword search. Mirrors the browser rail visually, but
// every row is a real database session and the search hits message bodies too.

import { MessageSquarePlus, Pencil, Search, Trash2, X } from 'lucide-react'
import { useEffect, useState } from 'react'

import { Badge, Button, TextInput } from '../../components/controls'
import { fmtRelative } from '../../lib/format'
import { useStore } from '../../stores/createStore'
import { abortSession } from '../../stores/agent'
import {
  deleteSession,
  desktopStore,
  newSession,
  refreshSessions,
  renameSession,
  selectSession,
} from '../../stores/desktop'

export function DesktopSessionRail({
  drawer = false,
  onClose,
}: {
  drawer?: boolean
  onClose?: () => void
}) {
  const { sessions, activeSessionId } = useStore(desktopStore)
  const [query, setQuery] = useState('')
  const [renaming, setRenaming] = useState('')
  const [draft, setDraft] = useState('')
  const [confirmId, setConfirmId] = useState('')

  useEffect(() => {
    const timer = window.setTimeout(() => {
      void refreshSessions(query)
    }, 220)
    return () => window.clearTimeout(timer)
  }, [query])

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
            aria-label="Search sessions and messages"
            placeholder="Search sessions"
            value={query}
            onChange={(event) => setQuery(event.target.value)}
          />
        </div>
        <Button
          variant="secondary"
          onClick={() => void newSession()}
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
        {sessions.length === 0 ? (
          <li className="px-2 py-3 text-[11px] text-[var(--text-tertiary)]">No sessions match.</li>
        ) : null}
        {sessions.map((session) => {
          const active = session.id === activeSessionId
          return (
            <li key={session.id}>
              <div
                className={`group flex items-center gap-1 rounded-[var(--radius-sm)] px-1.5 py-1.5 ${
                  active ? 'bg-[var(--bg-elevated)]' : 'hover:bg-[var(--bg-hover)]'
                }`}
              >
                {renaming === session.id ? (
                  <input
                    autoFocus
                    aria-label="Session title"
                    value={draft}
                    onChange={(event) => setDraft(event.target.value)}
                    onBlur={() => setRenaming('')}
                    onKeyDown={(event) => {
                      if (event.key === 'Enter') {
                        void renameSession(session.id, draft)
                        setRenaming('')
                      } else if (event.key === 'Escape') {
                        setRenaming('')
                      }
                    }}
                    className="min-w-0 flex-1 rounded-[4px] border border-[var(--border-strong)] bg-[var(--bg-canvas)] px-1 py-0.5 text-[12px] outline-none"
                  />
                ) : (
                  <button
                    type="button"
                    onClick={() => void selectSession(session.id)}
                    onDoubleClick={() => {
                      setDraft(session.title)
                      setRenaming(session.id)
                    }}
                    title={`${session.title} · double-click to rename`}
                    className="min-w-0 flex-1 text-left"
                  >
                    <span className="block truncate text-[12px] text-[var(--text-primary)]">
                      {session.title}
                    </span>
                    <span className="flex items-center gap-1.5 text-[10px] text-[var(--text-tertiary)]">
                      <span>{fmtRelative(session.updated_at)}</span>
                      <span>·</span>
                      <span className="tnum">{session.message_count} msg</span>
                      <Badge
                        tone={session.permission_mode === 'plan' ? 'neutral' : 'accent'}
                        className="shrink-0 whitespace-nowrap"
                      >
                        {session.permission_mode.replace('_', '-')}
                      </Badge>
                    </span>
                  </button>
                )}
                <button
                  type="button"
                  onClick={() => {
                    setDraft(session.title)
                    setRenaming(session.id)
                  }}
                  title="Rename session"
                  aria-label={`Rename ${session.title}`}
                  className="flex-none rounded-[4px] p-1 text-[var(--text-tertiary)] opacity-0 group-hover:opacity-100 hover:text-[var(--text-primary)]"
                >
                  <Pencil size={12} strokeWidth={1.5} />
                </button>
                {confirmId === session.id ? (
                  <button
                    type="button"
                    onClick={() => {
                      void abortSession(session.id).then(() => deleteSession(session.id))
                      setConfirmId('')
                    }}
                    title="Delete this session and its transcript"
                    className="flex-none rounded-[4px] bg-[var(--error)] px-1.5 py-0.5 text-[10px] text-[var(--text-inverse)]"
                  >
                    Sure?
                  </button>
                ) : (
                  <button
                    type="button"
                    onClick={() => {
                      setConfirmId(session.id)
                      window.setTimeout(() => setConfirmId(''), 4000)
                    }}
                    title="Delete session (asks once)"
                    aria-label={`Delete ${session.title}`}
                    className="flex-none rounded-[4px] p-1 text-[var(--text-tertiary)] opacity-0 group-hover:opacity-100 hover:text-[var(--error-text)]"
                  >
                    <Trash2 size={12} strokeWidth={1.5} />
                  </button>
                )}
              </div>
            </li>
          )
        })}
      </ul>
    </div>
  )
}
