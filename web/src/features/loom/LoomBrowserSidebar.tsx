// Browser-mode Loom sidebar: local chat history, navigation, language and theme.
import { Activity, Cpu, MessageSquare, Monitor, Moon, Network, Pencil, Plug, Plus, Search, Sun, Trash2, X } from 'lucide-react'
import { useMemo, useState } from 'react'

import { WeftMark } from '../../components/WeftMark'
import { useI18n } from '../../i18n'
import { fmtRelative } from '../../lib/format'
import { useStore } from '../../stores/createStore'
import { chat, chatStore } from '../../stores/chat'
import { ui, uiStore, type ViewId } from '../../stores/ui'

const ITEMS: Array<{ id: ViewId; key: 'nav.workspace' | 'nav.models' | 'nav.cluster' | 'nav.connect' | 'nav.monitor'; icon: typeof Cpu }> = [
  { id: 'workspace', key: 'nav.workspace', icon: MessageSquare },
  { id: 'models', key: 'nav.models', icon: Cpu },
  { id: 'cluster', key: 'nav.cluster', icon: Network },
  { id: 'connect', key: 'nav.connect', icon: Plug },
  { id: 'monitor', key: 'nav.monitor', icon: Activity },
]

export function LoomBrowserSidebar({ drawer = false, onClose }: { drawer?: boolean; onClose?: () => void }) {
  const { sessions, activeId } = useStore(chatStore)
  const { view, theme } = useStore(uiStore)
  const { t, locale, toggle } = useI18n()
  const [query, setQuery] = useState('')
  const [renaming, setRenaming] = useState('')
  const filtered = useMemo(() => {
    const needle = query.trim().toLowerCase()
    return needle ? sessions.filter((session) => session.title.toLowerCase().includes(needle)) : sessions
  }, [sessions, query])
  const themeLabel = theme === 'system' ? t('sidebar.themeSystem') : theme === 'dark' ? t('sidebar.themeDark') : t('sidebar.themeLight')
  const themeIcon = theme === 'system' ? <Monitor size={13} /> : theme === 'dark' ? <Moon size={13} /> : <Sun size={13} />

  return (
    <aside className={`loom-sidebar ${drawer ? 'h-full w-full' : 'hidden lg:flex'}`} aria-label="Primary navigation">
      <div className="loom-sidebar-head">
        <WeftMark size={22} className="text-[var(--accent)]" />
        <span className="loom-wordmark min-w-0 flex-1 truncate">Weft Loom</span>
        <button
          type="button"
          onClick={() => chat.newSession()}
          className="loom-iconbtn bg-[var(--accent)] text-[var(--text-inverse)]"
          aria-label={t('sidebar.new')}
          title={t('sidebar.new')}
        >
          <Plus size={14} strokeWidth={2} />
        </button>
        {drawer ? (
          <button type="button" onClick={onClose} className="loom-iconbtn" aria-label="Close sessions">
            <X size={14} />
          </button>
        ) : null}
      </div>
      <div className="loom-search">
        <Search size={11} strokeWidth={1.7} />
        <input aria-label={t('sidebar.search')} placeholder={t('sidebar.searchShort')} value={query} onChange={(event) => setQuery(event.target.value)} />
      </div>
      <div className="scroll-y min-h-0 flex-1 px-2 pb-1">
        {filtered.length === 0 ? <p className="px-2 py-3 text-[11px] text-[var(--text-tertiary)]">{t('sidebar.empty')}</p> : null}
        {filtered.map((session) => {
          const active = session.id === activeId
          return (
            <div key={session.id} className={`loom-session ${active ? 'active' : ''}`}>
              <span className={`loom-dot mt-1.5 ${active ? 'ok' : ''}`} />
              {renaming === session.id ? (
                <input
                  autoFocus
                  defaultValue={session.title}
                  aria-label="Session title"
                  onBlur={(event) => {
                    chat.rename(session.id, event.target.value)
                    setRenaming('')
                  }}
                  onKeyDown={(event) => {
                    if (event.key === 'Enter') {
                      chat.rename(session.id, event.currentTarget.value)
                      setRenaming('')
                    } else if (event.key === 'Escape') setRenaming('')
                  }}
                  className="min-w-0 flex-1 rounded-[5px] border border-[var(--border-subtle)] bg-[var(--bg-wash)] px-1 py-0.5 text-[12px] outline-none"
                />
              ) : (
                <button type="button" onClick={() => chat.select(session.id)} onDoubleClick={() => setRenaming(session.id)} className="min-w-0 flex-1 text-left">
                  <span className="loom-session-title">{session.title}</span>
                  <span className="loom-session-meta tnum block">
                    {fmtRelative(session.updatedAt)} · {session.messages.filter((message) => message.role === 'user').length} turns
                  </span>
                </button>
              )}
              <div className="loom-session-actions">
                <button type="button" aria-label="Rename session" title={t('sidebar.renameHint')} onClick={() => setRenaming(session.id)} className="loom-iconbtn h-6 w-6">
                  <Pencil size={11} />
                </button>
                <button type="button" aria-label="Delete session" title={t('sidebar.deleteHint')} onClick={() => chat.remove(session.id)} className="loom-iconbtn h-6 w-6 hover:text-[var(--error-text)]">
                  <Trash2 size={11} />
                </button>
              </div>
            </div>
          )
        })}
      </div>
      <nav className="loom-nav" aria-label={t('nav.views')}>
        {ITEMS.map((item) => {
          const Icon = item.icon
          return (
            <button key={item.id} type="button" onClick={() => ui.setView(item.id)} className={`loom-nav-item ${view === item.id ? 'active' : ''}`}>
              <Icon size={14} strokeWidth={1.6} className="flex-none" />
              <span>{t(item.key)}</span>
            </button>
          )
        })}
      </nav>
      <div className="loom-sidebar-foot">
        <div className="loom-footrow">
          <span className="text-[10px] text-[var(--text-tertiary)]">{t('sidebar.language')}</span>
          <div className="loom-seg">
            <button type="button" aria-pressed={locale === 'zh-CN'} onClick={() => locale !== 'zh-CN' && toggle()}>中</button>
            <button type="button" aria-pressed={locale === 'en-US'} onClick={() => locale !== 'en-US' && toggle()}>EN</button>
          </div>
        </div>
        <div className="loom-footrow">
          <span className="text-[10px] text-[var(--text-tertiary)]">{t('sidebar.theme')}</span>
          <button type="button" onClick={() => ui.toggleTheme()} className="flex items-center gap-1.5 rounded-full px-2 py-1 text-[10px] text-[var(--text-secondary)] hover:bg-[var(--bg-hover)]">
            {themeIcon}
            {themeLabel}
          </button>
        </div>
      </div>
    </aside>
  )
}
