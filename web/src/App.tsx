import { useEffect } from 'react'

import { ErrorBoundary } from './components/ErrorBoundary'
import { Toasts } from './components/feedback'
import { ApprovalModal } from './features/agent/ApprovalModal'
import { AuthModal } from './features/shell/AuthModal'
import { ClusterView } from './features/cluster/ClusterView'
import { ConnectView } from './features/connect/ConnectView'
import { DesktopWorkspace } from './features/desktop/DesktopWorkspace'
import { ModelsView } from './features/models/ModelsView'
import { MonitorView } from './features/monitor/MonitorView'
import { PreviewDrawer } from './features/workspace/PreviewDrawer'
import { WorkspaceView } from './features/workspace/WorkspaceView'
import { Rail } from './features/shell/Rail'
import { Topbar } from './features/shell/Topbar'
import { useStore } from './stores/createStore'
import { attachAgent, useAgent } from './stores/agent'
import { bootDesktop, caps } from './stores/desktop'
import { attachMedia, refreshProviders } from './stores/media'
import { refreshAll } from './stores/catalog'
import { bootstrapAuth } from './stores/auth'
import { startTelemetry } from './stores/telemetry'
import { applyTheme, ui, uiStore } from './stores/ui'

export function App() {
  const { view, theme } = useStore(uiStore)
  const approval = useAgent().approvals[0] ?? null

  useEffect(() => {
    applyTheme(theme)
  }, [theme])

  useEffect(() => {
    if (!caps.isDesktop) return
    void bootDesktop().then(async () => {
      await attachAgent()
      await attachMedia()
      await refreshProviders()
    })
  }, [])

  useEffect(() => {
    const query = window.matchMedia('(max-width: 1023px)')
    const sync = (): void => ui.setNarrow(query.matches)
    sync()
    query.addEventListener('change', sync)
    return () => query.removeEventListener('change', sync)
  }, [])

  useEffect(() => {
    // A drawer is a transient surface: changing view must not leave it floating.
    ui.setSessionsOpen(false)
  }, [view])

  useEffect(() => {
    let cancelled = false
    // `/health` first: when the server enforces a key and none is stored, this opens the
    // prompt and the telemetry timer stays paused instead of polling 401s.
    void bootstrapAuth().then((ready) => {
      if (cancelled) return
      startTelemetry()
      if (ready) void refreshAll()
    })
    return () => {
      cancelled = true
    }
  }, [])

  return (
    <div className="flex h-screen overflow-hidden bg-[var(--bg-canvas)] text-[var(--text-primary)]">
      <ErrorBoundary resetKey={view}>
        <Rail />
        <div className="flex min-w-0 flex-1 flex-col">
          <Topbar />
          <div className="flex min-h-0 flex-1">
            <main className="min-h-0 min-w-0 flex-1">
              <ErrorBoundary resetKey={view}>
                {view === 'workspace' ? (
                  caps.isDesktop ? <DesktopWorkspace /> : <WorkspaceView />
                ) : null}
                {view === 'models' ? <ModelsView /> : null}
                {view === 'cluster' ? <ClusterView /> : null}
                {view === 'connect' ? <ConnectView /> : null}
                {view === 'monitor' ? <MonitorView /> : null}
              </ErrorBoundary>
            </main>
            <PreviewDrawer />
          </div>
        </div>
      </ErrorBoundary>
      <Toasts />
      {!caps.isDesktop ? <AuthModal /> : null}
      <ApprovalModal request={approval} />
    </div>
  )
}
