// Single 48px Loom titlebar: identity on the left, one Engine Pulse capsule on the right.
import { Download, FolderOpen, KeyRound, Menu, Pencil } from 'lucide-react'
import { useState } from 'react'

import { WeftMark } from '../../components/WeftMark'
import { useI18n } from '../../i18n'
import { useStore } from '../../stores/createStore'
import { desktop } from '../../api/desktop'
import { desktopStore, caps, renameSession } from '../../stores/desktop'
import { chat, chatStore } from '../../stores/chat'
import { ui, uiStore } from '../../stores/ui'
import { isImeComposing, markCompositionEnd } from '../../lib/ime'
import { openAuth } from '../../stores/auth'
import { EnginePulse } from './EnginePulse'

const TITLES = {
  workspace: 'Workspace',
  models: 'Models',
  cluster: 'Cluster',
  monitor: 'Monitor',
  connect: 'Connect',
} as const

function folderName(root: string): string {
  const parts = root.split(/[\\/]/).filter(Boolean)
  return parts[parts.length - 1] ?? root
}

export function LoomTopbar() {
  const { view, railNarrow, sessionsOpen } = useStore(uiStore)
  const { session, profiles } = useStore(desktopStore)
  const browser = useStore(chatStore)
  const { t, locale, toggle } = useI18n()
  const [editing, setEditing] = useState(false)
  const [draft, setDraft] = useState('')
  const active = profiles.find((profile) => profile.is_active) ?? profiles[0] ?? null
  const browserTitle = browser.sessions.find((entry) => entry.id === browser.activeId)?.title
  const rawTitle = view === 'workspace' ? ((caps.isDesktop ? session?.title : browserTitle) ?? t('New session')) : t(TITLES[view])
  const title = rawTitle === 'New session' || rawTitle === '新会话' ? t('New session') : rawTitle
  const [exporting, setExporting] = useState(false)

  const exportMarkdown = async (): Promise<void> => {
    if (!session || exporting) return
    setExporting(true)
    try {
      const path = await desktop.sessions.exportMarkdown(session.id)
      ui.toast(t('Exported to {path}', { path }), 'success')
    } catch (error) {
      ui.toast(error instanceof Error ? error.message : String(error), 'error')
    } finally {
      setExporting(false)
    }
  }

  const saveTitle = (): void => {
    const clean = draft.trim()
    if (!caps.isDesktop && browser.activeId && clean && clean !== browserTitle) {
      chat.rename(browser.activeId, clean)
    } else if (session && clean && clean !== session.title) {
      void renameSession(session.id, clean)
    }
    setEditing(false)
  }

  return (
    <header className="loom-topbar">
      <button
        type="button"
        className="loom-iconbtn"
        aria-label="Toggle sidebar"
        title={t('Sessions')}
        onClick={() => (railNarrow ? ui.setSessionsOpen(!sessionsOpen) : ui.toggleRail())}
      >
        <Menu size={16} strokeWidth={1.7} />
      </button>

      <div className="flex min-w-0 items-center gap-2">
        <span className="hidden text-[var(--text-secondary)] sm:flex">
          <WeftMark size={20} />
        </span>
        {editing && view === 'workspace' ? (
          <input
            autoFocus
            value={draft}
            aria-label="Session title"
            onChange={(event) => setDraft(event.target.value)}
            onCompositionEnd={markCompositionEnd}
            onBlur={saveTitle}
            onKeyDown={(event) => {
              if (isImeComposing(event)) return
              if (event.key === 'Enter') saveTitle()
              if (event.key === 'Escape') {
                event.stopPropagation()
                setEditing(false)
              }
            }}
            className="h-7 w-[min(320px,42vw)] rounded-[var(--radius-sm)] border border-[var(--border-subtle)] bg-[var(--bg-wash)] px-2 text-[12px] outline-none"
          />
        ) : (
          <button
            type="button"
            disabled={view !== 'workspace' || (!session && caps.isDesktop)}
            onClick={() => {
              setDraft(caps.isDesktop ? session?.title ?? '' : browserTitle ?? '')
              setEditing(true)
            }}
            title={t('Click to rename in place')}
            className="group flex min-w-0 items-center gap-1.5 rounded-[6px] px-1 py-1 text-[12px] font-medium text-[var(--text-primary)] disabled:cursor-default"
          >
            <span className="max-w-[min(360px,46vw)] truncate">{title}</span>
            {view === 'workspace' && (session || browserTitle) ? (
              <Pencil
                size={10}
                strokeWidth={1.6}
                className="flex-none text-[var(--text-tertiary)] opacity-0 group-hover:opacity-100"
              />
            ) : null}
          </button>
        )}
        {session?.workspace_root ? (
          <span className="loom-folder hidden min-w-0 items-center gap-1 rounded-[var(--radius-pill)] bg-[var(--bg-wash)] px-2 py-1 text-[10px] text-[var(--text-secondary)] sm:inline-flex">
            <FolderOpen size={10} strokeWidth={1.6} className="flex-none" />
            <span className="max-w-[150px] truncate">{folderName(session.workspace_root)}</span>
          </span>
        ) : null}
      </div>

      <div className="flex-1" />

      {!caps.isDesktop ? (
        <button type="button" onClick={openAuth} className="loom-iconbtn" aria-label="API key" title={t('Open')}>
          <KeyRound size={14} strokeWidth={1.7} />
        </button>
      ) : null}

      {caps.isDesktop && view === 'workspace' && session ? (
        <button
          type="button"
          onClick={() => void exportMarkdown()}
          disabled={exporting}
          className="loom-pill px-2 sm:px-2.5"
          aria-label={t('Export Markdown')}
          title={t('Export Markdown')}
          data-testid="export-markdown"
        >
          <Download size={12} strokeWidth={1.7} />
          <span className="hidden sm:inline">{t('Export Markdown')}</span>
        </button>
      ) : null}

      <button
        type="button"
        onClick={toggle}
        className="loom-pill px-2 sm:px-2.5"
        aria-label="Toggle language"
        title={t('Language')}
      >
        <span className="sm:hidden">{locale === 'zh-CN' ? '中' : 'EN'}</span>
        <span className="hidden sm:inline">{locale === 'zh-CN' ? '中 / EN' : 'EN / 中'}</span>
      </button>

      <EnginePulse compat={(active?.kind ?? 'weft') !== 'weft'} />
    </header>
  )
}
