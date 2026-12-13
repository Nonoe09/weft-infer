import { useEffect } from 'react'

import { ErrorBoundary } from './components/ErrorBoundary'
import { Toasts } from './components/feedback'
import { AuthModal } from './features/shell/AuthModal'
import { ClusterView } from './features/cluster/ClusterView'
import { ConnectView } from './features/connect/ConnectView'
import { ModelsView } from './features/models/ModelsView'
import { MonitorView } from './features/monitor/MonitorView'
import { PreviewDrawer } from './features/workspace/PreviewDrawer'
import { WorkspaceView } from './features/workspace/WorkspaceView'
import { Rail } from './features/shell/Rail'
import { Topbar } from './features/shell/Topbar'
import { useStore } from './stores/createStore'
import { refreshAll } from './stores/catalog'
import { bootstrapAuth } from './stores/auth'
import { startTelemetry } from './stores/telemetry'
import { applyTheme, uiStore } from './stores/ui'

export function App() {
  const { view, theme } = useStore(uiStore)

  useEffect(() => {
    applyTheme(theme)
  }, [theme])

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
      <Rail />
      <div className="flex min-w-0 flex-1 flex-col">
        <Topbar />
        <main className="min-h-0 flex-1">
          <ErrorBoundary resetKey={view}>
            {view === 'workspace' ? <WorkspaceView /> : null}
            {view === 'models' ? <ModelsView /> : null}
            {view === 'cluster' ? <ClusterView /> : null}
            {view === 'connect' ? <ConnectView /> : null}
            {view === 'monitor' ? <MonitorView /> : null}
          </ErrorBoundary>
        </main>
      </div>
      <PreviewDrawer />
      <Toasts />
      <AuthModal />
    </div>
  )
}
