import { Download, FileJson, MessageSquarePlus, Search, Settings2, Trash2 } from 'lucide-react'
import { useMemo, useState } from 'react'

import { Badge, Button, Field, Select, TextInput } from '../../components/controls'
import { useStore } from '../../stores/createStore'
import { chat, chatStore } from '../../stores/chat'
import { downloadText, sessionJson, sessionMarkdown } from '../../lib/export'
import { fmtRelative } from '../../lib/format'
import type { Priority } from '../../api/types'

function ParamsPanel() {
  const { sessions, activeId } = useStore(chatStore)
  const session = sessions.find((s) => s.id === activeId)
  if (!session) return null
  const { params } = session
  return (
    <div className="flex flex-col gap-2 border-t border-[var(--border-subtle)] px-2 py-2">
      <Field label="System prompt">
        <textarea
          value={params.system}
          rows={2}
          onChange={(event) => chat.updateParams({ system: event.target.value })}
          className="w-full resize-y rounded-[var(--radius-sm)] border border-[var(--border-subtle)] bg-[var(--bg-elevated)] px-2 py-1 text-[12px] outline-none focus:border-[var(--border-strong)]"
        />
      </Field>
      <div className="grid grid-cols-2 gap-2">
        <Field label="temperature" hint={params.temperature.toFixed(2)}>
          <input
            type="range"
            min={0}
            max={1.5}
            step={0.05}
            value={params.temperature}
            onChange={(event) => chat.updateParams({ temperature: Number(event.target.value) })}
          />
        </Field>
        <Field label="top_p" hint={params.top_p.toFixed(2)}>
          <input
            type="range"
            min={0.1}
            max={1}
            step={0.05}
            value={params.top_p}
            onChange={(event) => chat.updateParams({ top_p: Number(event.target.value) })}
          />
        </Field>
      </div>
      <div className="grid grid-cols-2 gap-2">
        <Field label="max_tokens">
          <TextInput
            type="number"
            min={1}
            max={4096}
            value={params.max_tokens}
            onChange={(event) => chat.updateParams({ max_tokens: Number(event.target.value) || 1 })}
          />
        </Field>
        <Field label="X-Weft-Priority">
          <Select
            value={params.priority}
            onChange={(event) => chat.setPriority(event.target.value as Priority)}
          >
            <option value="interactive">interactive</option>
            <option value="agent">agent</option>
            <option value="background">background</option>
          </Select>
        </Field>
      </div>
      <p className="text-[10px] leading-relaxed text-[var(--text-tertiary)]">
        Priority is sent as a request field and echoed in <span className="font-mono">X-Weft-Priority</span>.
      </p>
    </div>
  )
}

export function SessionRail() {
  const { sessions, activeId, streamingId } = useStore(chatStore)
  const [query, setQuery] = useState('')
  const [showParams, setShowParams] = useState(false)
  const [renaming, setRenaming] = useState<string | null>(null)

  const filtered = useMemo(() => {
    const needle = query.trim().toLowerCase()
    return needle.length === 0 ? sessions : sessions.filter((s) => s.title.toLowerCase().includes(needle))
  }, [sessions, query])

  return (
    <div className="flex h-full w-[240px] flex-none flex-col border-r border-[var(--border-subtle)] bg-[var(--bg-surface)]">
      <div className="flex items-center gap-1.5 p-2">
        <div className="relative flex-1">
          <Search
            size={12}
            strokeWidth={1.5}
            className="pointer-events-none absolute left-2 top-1/2 -translate-y-1/2 text-[var(--text-tertiary)]"
          />
          <TextInput
            className="pl-6"
            placeholder="Search sessions"
            value={query}
            onChange={(event) => setQuery(event.target.value)}
          />
        </div>
        <Button
          variant="secondary"
          onClick={() => chat.newSession()}
          title="New session"
          icon={<MessageSquarePlus size={13} strokeWidth={1.5} />}
        />
      </div>

      <ul className="scroll-y min-h-0 flex-1 px-1">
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
                  className="min-w-0 flex-1 text-left"
                >
                  {renaming === session.id ? (
                    <TextInput
                      autoFocus
                      defaultValue={session.title}
                      onBlur={(event) => {
                        chat.rename(session.id, event.target.value)
                        setRenaming(null)
                      }}
                      onKeyDown={(event) => {
                        if (event.key === 'Enter') {
                          chat.rename(session.id, event.currentTarget.value)
                          setRenaming(null)
                        }
                      }}
                    />
                  ) : (
                    <>
                      <p className="truncate text-[12px] text-[var(--text-primary)]">{session.title}</p>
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
                  onClick={() => chat.remove(session.id)}
                  className="opacity-0 transition-opacity hover:text-[var(--error)] group-hover:opacity-100"
                >
                  <Trash2 size={12} strokeWidth={1.5} />
                </button>
              </div>
            </li>
          )
        })}
      </ul>

      <div className="flex items-center gap-1 border-t border-[var(--border-subtle)] px-2 py-1.5">
        <span className="mr-auto text-[10px] uppercase tracking-wide text-[var(--text-tertiary)]">
          export
        </span>
        <button
          type="button"
          title="Export as Markdown"
          onClick={() => {
            const session = sessions.find((entry) => entry.id === activeId)
            if (!session) return
            downloadText(`${session.title.slice(0, 40) || 'session'}.md`, 'text/markdown', sessionMarkdown(session))
          }}
          className="rounded-[4px] p-1 text-[var(--text-tertiary)] hover:bg-[var(--bg-hover)] hover:text-[var(--text-primary)]"
        >
          <Download size={12} strokeWidth={1.5} />
        </button>
        <button
          type="button"
          title="Export as JSON"
          onClick={() => {
            const session = sessions.find((entry) => entry.id === activeId)
            if (!session) return
            downloadText(`${session.title.slice(0, 40) || 'session'}.json`, 'application/json', sessionJson(session))
          }}
          className="rounded-[4px] p-1 text-[var(--text-tertiary)] hover:bg-[var(--bg-hover)] hover:text-[var(--text-primary)]"
        >
          <FileJson size={12} strokeWidth={1.5} />
        </button>
      </div>

      <div className="border-t border-[var(--border-subtle)]">
        <button
          type="button"
          onClick={() => setShowParams((value) => !value)}
          className="flex h-8 w-full items-center gap-2 px-3 text-[11px] uppercase tracking-wide text-[var(--text-tertiary)] hover:text-[var(--text-primary)]"
        >
          <Settings2 size={13} strokeWidth={1.5} />
          Parameters
        </button>
        {showParams ? <ParamsPanel /> : null}
      </div>
    </div>
  )
}
