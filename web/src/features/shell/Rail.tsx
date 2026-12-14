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
import { caps, desktopStore } from '../../stores/desktop'
import { ui, uiStore, type ViewId } from '../../stores/ui'

const ITEMS: Array<{ id: ViewId; label: string; icon: typeof Cpu; domId?: string }> = [
  { id: 'workspace', label: 'Workspace', icon: MessageSquare, domId: 'tab-chat' },
  { id: 'models', label: 'Models', icon: Cpu },
  { id: 'cluster', label: 'Cluster', icon: Network },
  { id: 'connect', label: 'Connect', icon: Plug },
  { id: 'monitor', label: 'Monitor', icon: Activity, domId: 'tab-sys' },
]

export function Rail() {
  const { view, railCollapsed, railNarrow, theme } = useStore(uiStore)
  const { profiles } = useStore(desktopStore)
  const active = profiles.find((profile) => profile.is_active) ?? profiles[0] ?? null
  // Only a Weft engine has Models / Cluster / Monitor; a compat profile keeps chat + connect.
  const consoleMode = !caps.isDesktop || (active?.kind ?? 'weft') === 'weft'
  const items = consoleMode ? ITEMS : ITEMS.filter((item) => item.id === 'workspace' || item.id === 'connect')
  // Under 1024 px the rail is an icon strip; the explicit toggle only applies above it.
  const collapsed = railCollapsed || railNarrow
  const width = collapsed ? 'var(--rail-w-collapsed)' : 'var(--rail-w)'

  return (
    <aside
      aria-label="Primary navigation"
      className="flex h-full flex-none flex-col border-r border-[var(--border-subtle)] bg-[var(--bg-surface)]"
      style={{ width, transition: 'width var(--dur) var(--ease)' }}
    >
      <div
        className={`flex h-[var(--topbar-h)] flex-none items-center gap-2 border-b border-[var(--border-subtle)] ${
          collapsed ? 'justify-center px-0' : 'px-3'
        }`}
      >
        {/* Compact `W` wordmark: two strokes meeting at a baseline vertex so the
            56 px rail still reads as "weft" instead of a lone bar. */}
        <span className="grid h-5 w-5 place-items-center" aria-hidden="true">
          <svg viewBox="0 0 16 16" className="h-4 w-4" fill="none" strokeWidth="1.9" strokeLinecap="round" strokeLinejoin="round" stroke="currentColor">
            <path d="M2 3.5 5 12.5 8 6.5 11 12.5 14 3.5" className="text-[var(--text-primary)]" />
          </svg>
        </span>
        {!collapsed ? (
          <span className="text-[12px] font-medium tracking-[0.08em]">weft</span>
        ) : null}
      </div>

      <nav className="flex flex-1 flex-col gap-0.5 p-2" aria-label="Views">
        {items.map((item) => {
          const Icon = item.icon
          const active = view === item.id
          return (
            <button
              key={item.id}
              id={item.domId}
              type="button"
              title={collapsed ? item.label : undefined}
              aria-label={item.label}
              aria-current={active ? 'page' : undefined}
              onClick={() => ui.setView(item.id)}
              className={`relative flex h-8 w-full items-center gap-2 rounded-[var(--radius-sm)] px-2 text-[12px] transition-colors ${
                collapsed ? 'justify-center' : ''
              } ${
                active
                  ? 'bg-[var(--bg-elevated)] text-[var(--text-primary)]'
                  : 'text-[var(--text-secondary)] hover:bg-[var(--bg-hover)] hover:text-[var(--text-primary)]'
              }`}
            >
              {active ? (
                <span className="absolute top-1/2 left-0 h-4 w-[2px] -translate-y-1/2 rounded-full bg-[var(--text-primary)]" />
              ) : null}
              <Icon size={16} strokeWidth={1.5} className="flex-none" />
              {!collapsed ? <span className="truncate">{item.label}</span> : null}
            </button>
          )
        })}
      </nav>

      <div className="flex flex-col gap-1 border-t border-[var(--border-subtle)] p-2">
        {!collapsed ? (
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
          title={`Switch to ${theme === 'dark' ? 'light' : 'dark'} theme`}
          aria-label={`Switch to ${theme === 'dark' ? 'light' : 'dark'} theme`}
          className={`flex h-8 w-full items-center gap-2 rounded-[var(--radius-sm)] px-2 text-[12px] text-[var(--text-secondary)] hover:bg-[var(--bg-hover)] hover:text-[var(--text-primary)] ${
            collapsed ? 'justify-center' : ''
          }`}
        >
          {theme === 'dark' ? <Sun size={16} strokeWidth={1.5} /> : <Moon size={16} strokeWidth={1.5} />}
          {!collapsed ? <span>{theme === 'dark' ? 'Light' : 'Dark'}</span> : null}
        </button>
        {!railNarrow ? (
          <button
            type="button"
            onClick={() => ui.toggleRail()}
            title={collapsed ? 'Expand rail' : 'Collapse rail'}
            aria-label={collapsed ? 'Expand rail' : 'Collapse rail'}
            aria-expanded={!collapsed}
            className={`flex h-8 w-full items-center gap-2 rounded-[var(--radius-sm)] px-2 text-[12px] text-[var(--text-secondary)] hover:bg-[var(--bg-hover)] hover:text-[var(--text-primary)] ${
              collapsed ? 'justify-center' : ''
            }`}
          >
            {collapsed ? (
              <ChevronRight size={16} strokeWidth={1.5} />
            ) : (
              <ChevronLeft size={16} strokeWidth={1.5} />
            )}
            {!collapsed ? <span>Collapse</span> : null}
          </button>
        ) : null}
      </div>
    </aside>
  )
}
