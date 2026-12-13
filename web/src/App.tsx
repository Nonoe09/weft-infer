import { useEffect } from 'react'

import { ErrorBoundary } from './components/ErrorBoundary'
import { Toasts } from './components/feedback'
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
import { startTelemetry } from './stores/telemetry'
import { applyTheme, uiStore } from './stores/ui'

export function App() {
  const { view, theme } = useStore(uiStore)

  useEffect(() => {
    applyTheme(theme)
  }, [theme])

  useEffect(() => {
    startTelemetry()
    void refreshAll()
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
    </div>
  )
}
