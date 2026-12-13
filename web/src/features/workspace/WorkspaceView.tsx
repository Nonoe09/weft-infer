import { PanelLeft } from 'lucide-react'
import { useEffect } from 'react'

import { Button } from '../../components/controls'
import { useStore } from '../../stores/createStore'
import { chatStore } from '../../stores/chat'
import { telemetryStore } from '../../stores/telemetry'
import { ui, uiStore } from '../../stores/ui'
import { ChatStream } from './ChatStream'
import { Composer } from './Composer'
import { LoadCard } from './LoadCard'
import { SessionRail } from './SessionRail'

export function WorkspaceView() {
  const telemetry = useStore(telemetryStore)
  const { railNarrow: narrow, sessionsOpen } = useStore(uiStore)
  const { sessions, activeId } = useStore(chatStore)
  const loaded = telemetry.data?.state.loaded === true
  const phase = telemetry.data?.state.phase ?? 'empty'
  const title = sessions.find((s) => s.id === activeId)?.title ?? 'New session'

  useEffect(() => {
    if (!sessionsOpen) return
    const onKey = (event: KeyboardEvent): void => {
      if (event.key === 'Escape') ui.setSessionsOpen(false)
    }
    window.addEventListener('keydown', onKey)
    return () => window.removeEventListener('keydown', onKey)
  }, [sessionsOpen])

  return (
    <div className="flex h-full min-h-0">
      {!narrow ? <SessionRail /> : null}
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
            <span className="min-w-0 truncate text-[11px] text-[var(--text-tertiary)]">{title}</span>
          </div>
        ) : null}
        {loaded ? (
          <>
            <ChatStream />
            <Composer />
          </>
        ) : (
          <div className="scroll-y min-h-0 flex-1 p-4 sm:p-6">
            <LoadCard />
            {phase === 'failed' ? (
              <p className="mx-auto mt-3 max-w-[560px] text-[11px] text-[var(--error-text)]">
                last load failed: {telemetry.data?.state.message}
              </p>
            ) : null}
            {phase === 'loading' ? (
              <p className="mx-auto mt-3 max-w-[560px] text-[11px] text-[var(--text-tertiary)]">
                loading {telemetry.data?.state.message}…
              </p>
            ) : null}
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
            <SessionRail drawer onClose={() => ui.setSessionsOpen(false)} />
          </div>
        </div>
      ) : null}
    </div>
  )
}
