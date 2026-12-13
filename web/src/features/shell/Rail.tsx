import {
  Activity,
  ChevronLeft,
  ChevronRight,
  Cpu,
  MessageSquare,
  Network,
  Plug,
  Sun,
  Moon,
} from 'lucide-react'

import { absoluteUrl } from '../../api/hostBridge'
import { useStore } from '../../stores/createStore'
import { ui, uiStore, type ViewId } from '../../stores/ui'

const ITEMS: Array<{ id: ViewId; label: string; icon: typeof Cpu; domId?: string }> = [
  { id: 'workspace', label: 'Workspace', icon: MessageSquare, domId: 'tab-chat' },
  { id: 'models', label: 'Models', icon: Cpu },
  { id: 'cluster', label: 'Cluster', icon: Network },
  { id: 'connect', label: 'Connect', icon: Plug },
  { id: 'monitor', label: 'Monitor', icon: Activity, domId: 'tab-sys' },
]

export function Rail() {
  const { view, railCollapsed, theme } = useStore(uiStore)
  const width = railCollapsed ? 'var(--rail-w-collapsed)' : 'var(--rail-w)'

  return (
    <aside
      className="flex h-full flex-none flex-col border-r border-[var(--border-subtle)] bg-[var(--bg-surface)]"
      style={{ width, transition: 'width var(--dur) var(--ease)' }}
    >
      <div className="flex h-[var(--topbar-h)] flex-none items-center gap-2 border-b border-[var(--border-subtle)] px-3">
        <span className="grid h-5 w-5 place-items-center">
          <span className="block h-3.5 w-[3px] rounded-full bg-[var(--text-primary)]" />
        </span>
        {!railCollapsed ? (
          <span className="text-[12px] font-medium tracking-[0.08em]">weft</span>
        ) : null}
      </div>

      <nav className="flex flex-1 flex-col gap-0.5 p-2" aria-label="Primary">
        {ITEMS.map((item) => {
          const Icon = item.icon
          const active = view === item.id
          return (
            <button
              key={item.id}
              id={item.domId}
              type="button"
              title={railCollapsed ? item.label : undefined}
              onClick={() => ui.setView(item.id)}
              className={`relative flex h-8 items-center gap-2 rounded-[var(--radius-sm)] px-2 text-[12px] transition-colors ${
                active
                  ? 'bg-[var(--bg-elevated)] text-[var(--text-primary)]'
                  : 'text-[var(--text-secondary)] hover:bg-[var(--bg-hover)] hover:text-[var(--text-primary)]'
              }`}
            >
              {active ? (
                <span className="absolute left-0 top-1/2 h-4 w-[2px] -translate-y-1/2 rounded-full bg-[var(--text-primary)]" />
              ) : null}
              <Icon size={15} strokeWidth={1.5} className="flex-none" />
              {!railCollapsed ? <span className="truncate">{item.label}</span> : null}
            </button>
          )
        })}
      </nav>

      <div className="flex flex-col gap-1 border-t border-[var(--border-subtle)] p-2">
        {!railCollapsed ? (
          <p
            className="truncate px-1 pb-1 text-[10px] text-[var(--text-tertiary)]"
            title={absoluteUrl('/')}
          >
            {absoluteUrl('/')}
          </p>
        ) : null}
        <button
          type="button"
          onClick={() => ui.toggleTheme()}
          title="Toggle theme"
          className="flex h-8 items-center gap-2 rounded-[var(--radius-sm)] px-2 text-[12px] text-[var(--text-secondary)] hover:bg-[var(--bg-hover)] hover:text-[var(--text-primary)]"
        >
          {theme === 'dark' ? <Sun size={15} strokeWidth={1.5} /> : <Moon size={15} strokeWidth={1.5} />}
          {!railCollapsed ? <span>{theme === 'dark' ? 'Light' : 'Dark'}</span> : null}
        </button>
        <button
          type="button"
          onClick={() => ui.toggleRail()}
          title={railCollapsed ? 'Expand rail' : 'Collapse rail'}
          className="flex h-8 items-center gap-2 rounded-[var(--radius-sm)] px-2 text-[12px] text-[var(--text-secondary)] hover:bg-[var(--bg-hover)] hover:text-[var(--text-primary)]"
        >
          {railCollapsed ? (
            <ChevronRight size={15} strokeWidth={1.5} />
          ) : (
            <ChevronLeft size={15} strokeWidth={1.5} />
          )}
          {!railCollapsed ? <span>Collapse</span> : null}
        </button>
      </div>
    </aside>
  )
}
