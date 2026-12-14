// Compact progress strip for the agent's todo board. One line when collapsed, the full
// checklist when expanded.

import { ChevronDown, ListTodo } from 'lucide-react'
import { useState } from 'react'

import type { TodoItem } from '../../api/desktop'
import { useI18n } from '../../i18n'

const MARK: Record<string, string> = {
  completed: 'text-[var(--exact)]',
  in_progress: 'text-[var(--approx)]',
  pending: 'text-[var(--text-tertiary)]',
}

function symbol(status: string): string {
  if (status === 'completed') return '✓'
  if (status === 'in_progress') return '▸'
  return '·'
}

export function TodoStrip({ todos }: { todos: TodoItem[] }) {
  const { t } = useI18n()
  const [open, setOpen] = useState(false)
  if (todos.length === 0) return null
  const done = todos.filter((t) => t.status === 'completed').length
  const current =
    todos.find((t) => t.status === 'in_progress') ?? todos.find((t) => t.status === 'pending')
  const ratio = todos.length === 0 ? 0 : done / todos.length
  return (
    <div className="flex-none border-b border-[var(--border-subtle)] bg-[var(--bg-surface)]">
      <button
        type="button"
        onClick={() => setOpen((value) => !value)}
        aria-expanded={open}
        className="flex h-8 w-full items-center gap-2 px-3 text-left hover:bg-[var(--bg-hover)]"
      >
        <ListTodo size={13} strokeWidth={1.5} className="flex-none text-[var(--text-tertiary)]" />
        <span className="h-1 w-20 flex-none overflow-hidden rounded-full bg-[var(--bg-elevated)]">
          <span
            className="block h-full rounded-full bg-[var(--exact)]"
            style={{ width: `${Math.round(ratio * 100)}%`, transition: 'width var(--dur) var(--ease)' }}
          />
        </span>
        <span className="tnum flex-none text-[10px] text-[var(--text-secondary)]">
          {done}/{todos.length}
        </span>
        <span className="min-w-0 flex-1 truncate text-[11px] text-[var(--text-secondary)]">
          {current?.content ?? t('all steps complete')}
        </span>
        <ChevronDown
          size={12}
          strokeWidth={1.5}
          className="flex-none text-[var(--text-tertiary)] transition-transform"
          style={{ transform: open ? 'rotate(180deg)' : 'none' }}
        />
      </button>
      {open ? (
        <ul className="scroll-y max-h-[180px] border-t border-[var(--border-subtle)] px-3 py-1.5">
          {todos.map((item, index) => (
            <li key={index} className="flex items-start gap-2 py-0.5 text-[11px]">
              <span className={`w-3 flex-none ${MARK[item.status] ?? MARK.pending}`}>{symbol(item.status)}</span>
              <span
                className={
                  item.status === 'completed'
                    ? 'text-[var(--text-tertiary)] line-through'
                    : 'text-[var(--text-secondary)]'
                }
              >
                {item.content}
              </span>
            </li>
          ))}
        </ul>
      ) : null}
    </div>
  )
}
