// Desktop shell state: profiles, SQLite sessions, workspace binding and permission mode.
// Everything here is inert in a browser (caps.isDesktop === false) and never throws.

import {
  desktop,
  type AgentMessage,
  type DesktopProfile,
  type DesktopSession,
  type PermissionMode,
  type ProfileInput,
  type ProfileProbe,
  type SessionPatch,
  type SessionSummary,
  type TurnState,
  type WorkspaceSummary,
} from '../api/desktop'
import {
  hostCapabilities,
  setActiveProfileKind,
  setDesktopOrigin,
  weftConsole,
} from '../api/hostBridge'
import { createStore } from './createStore'
import { catalogStore, refreshAll, refreshRemoteModels, resetCatalog } from './catalog'
import { refreshCluster, resetCluster } from './cluster'
import { maybeAutoStartLocalEngine, refreshLocalEngine } from './localEngine'
import { restartTelemetry, stopTelemetry } from './telemetry'
import { ui, uiStore } from './ui'
import { seedTodos } from './agent'

export const caps = hostCapabilities()

export interface DesktopState {
  booted: boolean
  /** Did the active profile answer its probe at boot? Drives the cold-start card. */
  reachable: boolean
  busy: boolean
  error: string
  profiles: DesktopProfile[]
  activeProfileId: string
  sessions: SessionSummary[]
  activeSessionId: string
  session: DesktopSession | null
  messages: AgentMessage[]
  workspace: WorkspaceSummary | null
  turnStates: Record<string, TurnState>
}

export const desktopStore = createStore<DesktopState>({
  booted: false,
  reachable: true,
  busy: false,
  error: '',
  profiles: [],
  activeProfileId: '',
  sessions: [],
  activeSessionId: '',
  session: null,
  messages: [],
  workspace: null,
  turnStates: {},
})

function patch(update: Partial<DesktopState>): void {
  desktopStore.set((state) => ({ ...state, ...update }))
}

function describe(error: unknown): string {
  return error instanceof Error ? error.message : String(error)
}

function activeProfileForProbe(): DesktopProfile | null {
  const { profiles, activeProfileId } = desktopStore.get()
  return profiles.find((p) => p.id === activeProfileId) ?? profiles.find((p) => p.is_active) ?? null
}

export function activeProfile(): DesktopProfile | null {
  const { profiles, activeProfileId } = desktopStore.get()
  return profiles.find((p) => p.id === activeProfileId) ?? null
}

export async function refreshProfiles(): Promise<void> {
  const profiles = await desktop.profiles.list()
  const active = profiles.find((p) => p.is_active) ?? profiles[0] ?? null
  setDesktopOrigin(active?.base_url ?? '')
  setActiveProfileKind(active?.kind ?? 'weft')
  patch({ profiles, activeProfileId: active?.id ?? '' })
  keepViewForKind()
}

/** A compat profile has no Models/Cluster/Monitor pages, so a stale view must move. */
function keepViewForKind(): void {
  if (weftConsole()) return
  const current = uiStore.get().view
  if (current !== 'workspace' && current !== 'connect') ui.setView('workspace')
}

export async function refreshSessions(query = ''): Promise<void> {
  const sessions = await desktop.sessions.list(query.trim() || undefined)
  patch({ sessions })
}

export async function selectSession(id: string): Promise<void> {
  const detail = await desktop.sessions.get(id)
  const states = await desktop.sessions.turnStates(id).catch(() => [])
  patch({
    activeSessionId: id,
    session: detail.session,
    messages: detail.messages,
    workspace: null,
    turnStates: turnStateMap(states),
  })
  if (detail.session.workspace_root) {
    try {
      const workspace = await desktop.workspace.summary(detail.session.workspace_root)
      patch({ workspace })
    } catch {
      patch({ workspace: null })
    }
  }
  // The plan board is stored next to the session; show it before the next turn starts.
  try {
    seedTodos(id, await desktop.agent.todos(id))
  } catch {
    // A dead runtime still renders the transcript; the board simply stays empty.
  }
}

function turnStateMap(states: TurnState[]): Record<string, TurnState> {
  return Object.fromEntries(states.map((state) => [state.turn_id, state]))
}

/** Refresh the entry count/stack badge; cheap and safe to call after any file change. */
export async function refreshWorkspace(): Promise<void> {
  const root = desktopStore.get().session?.workspace_root ?? ''
  if (!root) {
    if (desktopStore.get().workspace) patch({ workspace: null })
    return
  }
  try {
    patch({ workspace: await desktop.workspace.summary(root) })
  } catch {
    // A folder can vanish or lose permissions mid-session; keep the last known summary.
  }
}

let workspaceTimer: ReturnType<typeof setTimeout> | null = null

/** Debounced: a turn can emit many tool events, but the badge only needs one update. */
export function scheduleWorkspaceRefresh(): void {
  if (workspaceTimer) return
  workspaceTimer = setTimeout(() => {
    workspaceTimer = null
    void refreshWorkspace()
  }, 400)
}

/** Re-read the active session after a turn so persisted messages replace the live view. */
export async function reloadActive(): Promise<void> {
  const id = desktopStore.get().activeSessionId
  if (!id) return
  try {
    const detail = await desktop.sessions.get(id)
    const states = await desktop.sessions.turnStates(id).catch(() => [])
    patch({ session: detail.session, messages: detail.messages, turnStates: turnStateMap(states) })
  } catch (error) {
    patch({ error: describe(error) })
  }
}

export async function refreshTurnStates(): Promise<void> {
  const id = desktopStore.get().activeSessionId
  if (!id) return
  try {
    const states = await desktop.sessions.turnStates(id)
    patch({ turnStates: turnStateMap(states) })
  } catch {
    // The transcript still renders; the Revert button stays enabled on stale data only.
  }
}

// Profiles may also change outside this store (another window, a CLI). Refreshing on the
// documented event keeps the shell honest without exporting the store itself.
if (typeof window !== 'undefined') {
  window.addEventListener('weft:profiles-changed', () => {
    void refreshProfiles().then(() => refreshBackendViews())
  })
  window.addEventListener('weft:engine-reconnected', () => patch({ reachable: true, error: '' }))
}

export async function bootDesktop(): Promise<void> {
  if (!caps.isDesktop || desktopStore.get().booted) return
  patch({ busy: true })
  try {
    await refreshProfiles()
    // Boot stage: probe the active profile and launch the bundled local engine before sessions.
    const active = activeProfileForProbe()
    await refreshLocalEngine()
    const probe = active ? await desktop.profiles.probe(active.id).catch(() => null) : null
    let sessions = await desktop.sessions.list()
    if (sessions.length === 0) {
      await desktop.sessions.create()
      sessions = await desktop.sessions.list()
    }
    patch({ booted: true, sessions, reachable: probe?.ok ?? false })
    if (!probe?.ok) void maybeAutoStartLocalEngine(active, true)
    if (sessions[0]) await selectSession(sessions[0].id)
  } catch (error) {
    patch({ error: describe(error) })
  } finally {
    patch({ busy: false })
  }
}

export async function newSession(): Promise<void> {
  try {
    const created = await desktop.sessions.create()
    const profile = activeProfile()
    if (profile) await desktop.sessions.update(created.id, { profile_id: profile.id })
    await refreshSessions()
    await selectSession(created.id)
  } catch (error) {
    patch({ error: describe(error) })
  }
}

export async function deleteSession(id: string): Promise<void> {
  try {
    await desktop.sessions.remove(id)
    const remaining = await desktop.sessions.list()
    patch({ sessions: remaining })
    if (desktopStore.get().activeSessionId === id) {
      if (remaining[0]) await selectSession(remaining[0].id)
      else await newSession()
    }
  } catch (error) {
    patch({ error: describe(error) })
  }
}

/** Rename any session from the rail, not only the open one. */
export async function renameSession(id: string, title: string): Promise<void> {
  const clean = title.trim()
  if (clean.length === 0) return
  try {
    const next = await desktop.sessions.update(id, { title: clean })
    if (desktopStore.get().activeSessionId === id) patch({ session: next })
    await refreshSessions()
  } catch (error) {
    patch({ error: describe(error) })
  }
}

export async function updateActiveSession(update: SessionPatch): Promise<void> {
  const session = desktopStore.get().session
  if (!session) return
  try {
    const next = await desktop.sessions.update(session.id, update)
    patch({ session: next })
    await refreshSessions()
    if (update.workspace_root !== undefined) await refreshWorkspace()
  } catch (error) {
    patch({ error: describe(error) })
  }
}

export async function setPermission(mode: PermissionMode): Promise<void> {
  await updateActiveSession({ permission_mode: mode })
}

export async function bindWorkspace(): Promise<void> {
  try {
    const picked = await desktop.workspace.pick()
    if (!picked) return
    await updateActiveSession({ workspace_root: picked })
    const workspace = await desktop.workspace.summary(picked)
    patch({ workspace })
  } catch (error) {
    patch({ error: describe(error) })
  }
}

/** Drop the folder: the session becomes pure chat, with file and shell tools disabled. */
export async function unbindWorkspace(): Promise<void> {
  const session = desktopStore.get().session
  if (!session) return
  try {
    const next = await desktop.sessions.update(session.id, { workspace_root: '' })
    patch({ session: next, workspace: null })
    await refreshSessions()
  } catch (error) {
    patch({ error: describe(error) })
  }
}

export async function saveProfile(input: ProfileInput): Promise<DesktopProfile | null> {
  try {
    const saved = await desktop.profiles.save(input)
    await refreshProfiles()
    await refreshBackendViews()
    return saved
  } catch (error) {
    patch({ error: describe(error) })
    return null
  }
}

async function refreshBackendViews(): Promise<void> {
  // The console may be pointed at a different host now: drop every cached view before
  // asking the new profile for its data.
  if (!weftConsole()) {
    // A generic /v1 endpoint has no telemetry, cluster or model manager. Polling them
    // would only paint a false "offline"; fetch the model list and stop there.
    stopTelemetry()
    resetCatalog()
    resetCluster()
    await refreshRemoteModels()
    patch({ reachable: !catalogStore.get().offline })
    keepViewForKind()
    return
  }
  restartTelemetry()
  resetCatalog()
  resetCluster()
  await Promise.all([refreshAll(), refreshCluster()])
  patch({ reachable: !catalogStore.get().offline })
  keepViewForKind()
}

export async function activateProfile(id: string): Promise<void> {
  try {
    const session = desktopStore.get().session
    if (session) {
      try {
        await desktop.agent.abort(session.id)
      } catch {
        // A turn may not be running; abort is idempotent.
      }
    }
    await desktop.profiles.activate(id)
    await refreshProfiles()
    window.dispatchEvent(new CustomEvent('weft:profile-switched'))
    // Switching target re-points the current session, which is the whole point of the pill.
    if (session) await updateActiveSession({ profile_id: id, model: '' })
    await refreshBackendViews()
    void maybeAutoStartLocalEngine(activeProfile(), catalogStore.get().offline)
  } catch (error) {
    patch({ error: describe(error) })
  }
}

export async function probeProfile(id: string): Promise<ProfileProbe | null> {
  try {
    return await desktop.profiles.probe(id)
  } catch (error) {
    patch({ error: describe(error) })
    return null
  }
}

export async function deleteProfile(id: string): Promise<void> {
  try {
    await desktop.profiles.remove(id)
    await refreshProfiles()
    await refreshBackendViews()
  } catch (error) {
    patch({ error: describe(error) })
  }
}

export function clearDesktopError(): void {
  patch({ error: '' })
}

export function setDesktopError(message: string): void {
  patch({ error: message })
}

export function setActiveMessages(messages: AgentMessage[]): void {
  patch({ messages })
}

export function activeSession(): DesktopSession | null {
  return desktopStore.get().session
}
