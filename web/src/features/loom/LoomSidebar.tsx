// Quiet Loom sidebar: sessions, view navigation and the few global switches.
import {
  Activity,
  Cpu,
  MessageSquare,
  Monitor,
  Moon,
  Network,
  Pencil,
  Plug,
  Plus,
  Sun,
  Trash2,
  X,
} from 'lucide-react'
import { useEffect, useState } from 'react'

import { fmtRelative } from '../../lib/format'
import { useI18n } from '../../i18n'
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
import { caps } from '../../stores/desktop'
import { ui, uiStore, type ViewId } from '../../stores/ui'
import { ProfileSwitcher } from '../desktop/ProfileSwitcher'
import { WeftMark } from '../../components/WeftMark'
import { isImeComposing } from '../../lib/ime'
import { SidebarSearch } from './SidebarSearch'

const ITEMS: Array<{ id: ViewId; key: 'Workspace' | 'Models' | 'Cluster' | 'Connect' | 'Monitor'; icon: typeof Cpu }> = [
  { id: 'workspace', key: 'Workspace', icon: MessageSquare },
  { id: 'models', key: 'Models', icon: Cpu },
  { id: 'cluster', key: 'Cluster', icon: Network },
  { id: 'connect', key: 'Connect', icon: Plug },
  { id: 'monitor', key: 'Monitor', icon: Activity },
]

export function LoomSidebar({ drawer = false, onClose }: { drawer?: boolean; onClose?: () => void }) {
  const { sessions, activeSessionId, profiles } = useStore(desktopStore)
  const { view, theme } = useStore(uiStore)
  const { t, locale, toggle } = useI18n()
  const [query, setQuery] = useState('')
  const [renaming, setRenaming] = useState('')
  const [draft, setDraft] = useState('')
  const [confirmId, setConfirmId] = useState('')
  const active = profiles.find((profile) => profile.is_active) ?? profiles[0] ?? null
  const consoleMode = !caps.isDesktop || (active?.kind ?? 'weft') === 'weft'
  const items = consoleMode ? ITEMS : ITEMS.filter((item) => item.id === 'workspace' || item.id === 'connect')
  useEffect(() => {
    const timer = window.setTimeout(() => {
      void refreshSessions(query)
    }, 220)
    return () => window.clearTimeout(timer)
  }, [query])

  const themeIcon = theme === 'system' ? <Monitor size={13} /> : theme === 'dark' ? <Moon size={13} /> : <Sun size={13} />
  const themeLabel = theme === 'system' ? t('System') : theme === 'dark' ? t('Dark') : t('Light')

  return (
    <aside className={`loom-sidebar ${drawer ? 'h-full w-full' : 'hidden lg:flex'}`} aria-label={t('Primary navigation')}>
      <div className="loom-sidebar-head">
        <WeftMark size={22} className="text-[var(--accent)]" />
        <span className="loom-wordmark min-w-0 flex-1">
          <span className="truncate">Weft Loom</span>
          <span className="ml-1 rounded-full bg-[var(--accent-wash)] px-1.5 py-0.5 text-[8px] tracking-normal text-[var(--accent)]">
            β
          </span>
        </span>
        <button
          type="button"
          onClick={() => {
            ui.setView('workspace')
            void newSession()
          }}
          className="loom-iconbtn loom-newbtn"
          aria-label={t('New session')}
          title={t('New session')}
        >
          <Plus size={14} strokeWidth={2} />
        </button>
        {drawer ? (
          <button type="button" onClick={onClose} className="loom-iconbtn" aria-label="Close sessions">
            <X size={14} />
          </button>
        ) : null}
      </div>

      <SidebarSearch query={query} onChange={setQuery} />

      <div className="scroll-y min-h-0 flex-1 px-2 pb-1" aria-label={t('Sessions')}>
        {sessions.length === 0 ? (
          <div className="px-2 py-3 text-[11px] text-[var(--text-tertiary)]">
            <p>{query.trim() ? t('No sessions match “{query}”', { query: query.trim() }) : t('No sessions yet.')}</p>
            <p className="mt-0.5 text-[10px] opacity-80">
              {query.trim() ? t('Try another keyword or clear the search.') : t('Send a message to start a session.')}
            </p>
          </div>
        ) : null}
        {sessions.map((session) => {
          const isActive = session.id === activeSessionId
          return (
            <div key={session.id} className={`loom-session ${isActive ? 'active' : ''}`}>
              <span className={`loom-dot mt-1.5 ${isActive ? 'ok' : ''}`} />
              {renaming === session.id ? (
                <input
                  autoFocus
                  value={draft}
                  aria-label="Session title"
                  onChange={(event) => setDraft(event.target.value)}
                  onBlur={() => setRenaming('')}
                  onKeyDown={(event) => {
                    if (isImeComposing(event)) return
                    if (event.key === 'Enter') {
                      void renameSession(session.id, draft)
                      setRenaming('')
                    } else if (event.key === 'Escape') {
                      event.stopPropagation()
                      setRenaming('')
                    }
                  }}
                  className="min-w-0 flex-1 rounded-[5px] border border-[var(--border-subtle)] bg-[var(--bg-wash)] px-1 py-0.5 text-[12px] outline-none"
                />
              ) : (
                <button
                  type="button"
                  onClick={() => {
                    ui.setView('workspace')
                    void selectSession(session.id)
                  }}
                  onDoubleClick={() => {
                    setDraft(session.title)
                    setRenaming(session.id)
                  }}
                  title={`${session.title === 'New session' ? t('New session') : session.title} · ${t('Double-click to rename')}`}
                  className="min-w-0 flex-1 text-left"
                >
                  <span className="loom-session-title">
                    {session.title === 'New session' ? t('New session') : session.title}
                  </span>
                  <span className="loom-session-meta tnum block">
                    {fmtRelative(session.updated_at)} · {t('{n} msg', { n: session.message_count })}
                  </span>
                </button>
              )}
              <div className="loom-session-actions">
                <button
                  type="button"
                  aria-label={`Rename ${session.title}`}
                  title={t('Double-click to rename')}
                  onClick={() => {
                    setDraft(session.title)
                    setRenaming(session.id)
                  }}
                  className="loom-iconbtn h-6 w-6"
                >
                  <Pencil size={11} />
                </button>
                {confirmId === session.id ? (
                  <button
                    type="button"
                    onClick={() => {
                      void abortSession(session.id).then(() => deleteSession(session.id))
                      setConfirmId('')
                    }}
                    className="h-6 rounded-[5px] bg-[var(--error)] px-1.5 text-[10px] text-[var(--text-inverse)]"
                  >
                    {t('Sure?')}
                  </button>
                ) : (
                  <button
                    type="button"
                    aria-label={`Delete ${session.title}`}
                    title={t('Delete session (asks once)')}
                    onClick={() => {
                      setConfirmId(session.id)
                      window.setTimeout(() => setConfirmId(''), 4000)
                    }}
                    className="loom-iconbtn h-6 w-6 hover:text-[var(--error-text)]"
                  >
                    <Trash2 size={11} />
                  </button>
                )}
              </div>
            </div>
          )
        })}
      </div>

      <nav className="loom-nav" aria-label={t('Views')}>
        {items.map((item) => {
          const Icon = item.icon
          return (
            <button
              key={item.id}
              type="button"
              id={item.id === 'workspace' ? 'tab-chat' : item.id === 'monitor' ? 'tab-sys' : undefined}
              onClick={() => ui.setView(item.id)}
              aria-current={view === item.id ? 'page' : undefined}
              className={`loom-nav-item ${view === item.id ? 'active' : ''}`}
            >
              <Icon size={14} strokeWidth={1.6} className="flex-none" />
              <span>{t(item.key)}</span>
            </button>
          )
        })}
      </nav>

      <div className="loom-sidebar-foot">
        <div className="loom-footrow">
          <span className="text-[10px] text-[var(--text-tertiary)]">{t('Profile')}</span>
          <ProfileSwitcher />
        </div>
        <div className="loom-footrow">
          <span className="text-[10px] text-[var(--text-tertiary)]">{t('Language')}</span>
          <div className="loom-seg">
            <button type="button" aria-pressed={locale === 'zh-CN'} onClick={() => locale !== 'zh-CN' && toggle()}>
              中
            </button>
            <button type="button" aria-pressed={locale === 'en-US'} onClick={() => locale !== 'en-US' && toggle()}>
              EN
            </button>
          </div>
        </div>
        <div className="loom-footrow">
          <span className="text-[10px] text-[var(--text-tertiary)]">{t('Theme')}</span>
          <button
            type="button"
            onClick={() => ui.toggleTheme()}
            className="flex items-center gap-1.5 rounded-full px-2 py-1 text-[10px] text-[var(--text-secondary)] hover:bg-[var(--bg-hover)] hover:text-[var(--text-primary)]"
            title={`${t('Theme')}: ${themeLabel}`}
          >
            {themeIcon}
            {themeLabel}
          </button>
        </div>
        <p className="mt-1 px-1 text-[10px] text-[var(--text-tertiary)] opacity-70">
          {locale === 'zh-CN' ? 'Weft Loom · 精工织纬' : 'Weft Loom · woven with care'} · v0.2.0
        </p>
      </div>
    </aside>
  )
}
