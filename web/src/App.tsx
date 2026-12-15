import { useEffect } from 'react'

import { ErrorBoundary } from './components/ErrorBoundary'
import { Toasts } from './components/feedback'
import { ApprovalModal } from './features/agent/ApprovalModal'
import { AuthModal } from './features/shell/AuthModal'
import { ModelSwitcher } from './features/shell/ModelSwitcher'
import { ClusterView } from './features/cluster/ClusterView'
import { ConnectView } from './features/connect/ConnectView'
import { DesktopWorkspace } from './features/desktop/DesktopWorkspace'
import { LoomBrowserSidebar } from './features/loom/LoomBrowserSidebar'
import { LoomSidebar } from './features/loom/LoomSidebar'
import { LoomTopbar } from './features/loom/LoomTopbar'
import { ModelsView } from './features/models/ModelsView'
import { MonitorView } from './features/monitor/MonitorView'
import { PreviewDrawer } from './features/workspace/PreviewDrawer'
import { WorkspaceView } from './features/workspace/WorkspaceView'
import { useStore } from './stores/createStore'
import { attachAgent, useAgent } from './stores/agent'
import { bootDesktop, caps } from './stores/desktop'
import { attachMedia, refreshProviders } from './stores/media'
import { refreshAll } from './stores/catalog'
import { refreshCluster } from './stores/cluster'
import { bootstrapAuth } from './stores/auth'
import { startTelemetry } from './stores/telemetry'
import { applyTheme, ui, uiStore } from './stores/ui'
import { useGlobalShortcuts } from './features/shell/useGlobalShortcuts'

export function App() {
  useGlobalShortcuts()
  const { view, theme, railNarrow, railCollapsed, sessionsOpen, switcherOpen } = useStore(uiStore)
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
    ui.setSessionsOpen(false)
  }, [view])

  useEffect(() => {
    const onReconnect = (): void => {
      void refreshAll()
      void refreshCluster()
    }
    window.addEventListener('weft:engine-reconnected', onReconnect)
    return () => window.removeEventListener('weft:engine-reconnected', onReconnect)
  }, [])

  useEffect(() => {
    let cancelled = false
    void bootstrapAuth().then((ready) => {
      if (cancelled) return
      startTelemetry()
      if (ready) void refreshAll()
    })
    return () => {
      cancelled = true
    }
  }, [])

  const Sidebar = caps.isDesktop ? LoomSidebar : LoomBrowserSidebar
  const pages = (
    <>
      {view === 'workspace' ? caps.isDesktop ? <DesktopWorkspace /> : <WorkspaceView /> : null}
      {view === 'models' ? <ModelsView /> : null}
      {view === 'cluster' ? <ClusterView /> : null}
      {view === 'connect' ? <ConnectView /> : null}
      {view === 'monitor' ? <MonitorView /> : null}
    </>
  )

  return (
    <div className="loom-shell">
      <ErrorBoundary resetKey={view}>
        <LoomTopbar />
        <div className="loom-body">
          {!railNarrow && !railCollapsed ? <Sidebar /> : null}
          <main className="loom-main min-w-0">
            <ErrorBoundary resetKey={view}>{pages}</ErrorBoundary>
            <PreviewDrawer />
          </main>
        </div>
        {railNarrow && sessionsOpen ? (
          <div className="fixed inset-x-0 top-[var(--topbar-h)] bottom-0 z-30 flex">
            <button
              type="button"
              aria-label="Close sessions"
              className="absolute inset-0 bg-black/40 backdrop-blur-[1px]"
              onClick={() => ui.setSessionsOpen(false)}
            />
            <div className="relative z-10 h-full w-[248px] max-w-[82vw] shadow-[var(--shadow-overlay)]">
              <Sidebar drawer onClose={() => ui.setSessionsOpen(false)} />
            </div>
          </div>
        ) : null}
      </ErrorBoundary>
      <Toasts />
      {!caps.isDesktop ? <AuthModal /> : null}
      <ApprovalModal request={approval} />
      <ModelSwitcher open={switcherOpen} onClose={() => ui.openSwitcher(false)} />
    </div>
  )
}
