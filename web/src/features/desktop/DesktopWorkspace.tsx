// Desktop workspace: SQLite sessions on the left, workspace bar + todo strip + transcript
// in the middle. Only mounted when HostCapabilities.isDesktop is true.

import { PanelLeft } from 'lucide-react'

import { Button } from '../../components/controls'
import { useStore } from '../../stores/createStore'
import { agentStore } from '../../stores/agent'
import { desktopStore } from '../../stores/desktop'
import { ui, uiStore } from '../../stores/ui'
import { TodoStrip } from '../agent/TodoStrip'
import { DesktopChat } from './DesktopChat'
import { DesktopComposer } from './DesktopComposer'
import { DesktopSessionRail } from './DesktopSessionRail'
import { WorkspaceBar } from './WorkspaceBar'

export function DesktopWorkspace() {
  const { railNarrow: narrow, sessionsOpen } = useStore(uiStore)
  const { booted, error, session } = useStore(desktopStore)
  const { todos } = useStore(agentStore)

  return (
    <div className="flex h-full min-h-0">
      {!narrow ? <DesktopSessionRail /> : null}
      <section className="flex min-w-0 flex-1 flex-col">
        {narrow ? (
          <div className="flex h-9 flex-none items-center gap-2 border-b border-[var(--border-subtle)] px-2">
            <Button
              variant="ghost"
              onClick={() => ui.setSessionsOpen(true)}
              title="Show sessions"
              aria-label="Show sessions"
              aria-expanded={sessionsOpen}
              icon={<PanelLeft size={14} strokeWidth={1.5} />}
            >
              Sessions
            </Button>
            <span className="min-w-0 truncate text-[11px] text-[var(--text-tertiary)]">
              {session?.title ?? 'New session'}
            </span>
          </div>
        ) : null}

        <WorkspaceBar />
        <TodoStrip todos={todos} />

        {error ? (
          <p className="flex-none border-b border-[var(--error)] bg-[var(--badge-error-bg)] px-3 py-1 text-[11px] text-[var(--error-text)]">
            {error}
          </p>
        ) : null}

        {booted ? (
          <>
            <DesktopChat />
            <DesktopComposer />
          </>
        ) : (
          <div className="flex min-h-0 flex-1 items-center justify-center">
            <p className="text-[12px] text-[var(--text-tertiary)]">Opening the local session store…</p>
          </div>
        )}
      </section>

      {narrow && sessionsOpen ? (
        <div className="fixed inset-x-0 top-[var(--topbar-h)] bottom-0 z-30 flex">
          <button
            type="button"
            aria-label="Close sessions"
            className="absolute inset-0 bg-black/45"
            onClick={() => ui.setSessionsOpen(false)}
          />
          <div className="relative z-10 h-full w-[280px] max-w-[82vw] shadow-[var(--shadow-overlay)]">
            <DesktopSessionRail drawer onClose={() => ui.setSessionsOpen(false)} />
          </div>
        </div>
      ) : null}
    </div>
  )
}
