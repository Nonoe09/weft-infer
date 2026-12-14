// Cluster topology + pairing actions. `GET /v1/system/cluster` is the only source of
// truth: the mesh view, the degraded banner and the topbar badge all read this store,
// which the single telemetry timer refreshes once per second.

import { ApiError, api } from '../api/client'
import { weftConsole } from '../api/hostBridge'
import type { ClusterConnectRequest, ClusterInfo } from '../api/types'
import { createStore } from './createStore'
import { ui } from './ui'

const PAIR_STORAGE = 'weft.console.cluster.last-pair'

export interface ClusterState {
  data: ClusterInfo | null
  error: string
  lastAt: number
  /** Last accepted pairing body, kept so `Reconnect` can replay it (psk included). */
  lastPair: ClusterConnectRequest | null
}

function isPair(value: unknown): value is ClusterConnectRequest {
  if (typeof value !== 'object' || value === null) return false
  const row = value as Record<string, unknown>
  return (
    typeof row.model_dir === 'string' &&
    typeof row.peer_host === 'string' &&
    typeof row.peer_port === 'number' &&
    typeof row.psk === 'string'
  )
}

function readPair(): ClusterConnectRequest | null {
  try {
    const raw = localStorage.getItem(PAIR_STORAGE)
    if (!raw) return null
    const parsed = JSON.parse(raw) as unknown
    return isPair(parsed) ? parsed : null
  } catch {
    return null
  }
}

function rememberPair(pair: ClusterConnectRequest | null): void {
  try {
    if (pair === null) localStorage.removeItem(PAIR_STORAGE)
    else localStorage.setItem(PAIR_STORAGE, JSON.stringify(pair))
  } catch {
    // Storage may be blocked; the in-memory copy still powers Reconnect this session.
  }
}

export const clusterStore = createStore<ClusterState>({
  data: null,
  error: '',
  lastAt: 0,
  lastPair: readPair(),
})

export function resetCluster(): void {
  clusterStore.set((s) => ({ ...s, data: null, error: '', lastAt: 0 }))
}

function messageOf(err: unknown, fallback: string): string {
  return err instanceof ApiError ? err.message : fallback
}

export async function refreshCluster(): Promise<void> {
  // Only a Weft engine exposes the mesh; a compat endpoint must not be probed for it.
  if (!weftConsole()) {
    clusterStore.set((s) => ({ ...s, data: null, error: '', lastAt: 0 }))
    return
  }
  try {
    const data = await api.cluster()
    clusterStore.set((s) => ({ ...s, data, error: '', lastAt: Date.now() }))
  } catch (err) {
    clusterStore.set((s) => ({ ...s, error: messageOf(err, 'cluster endpoint unavailable') }))
  }
}

/** `POST /v1/cluster/connect` answers 202; progress arrives through `loading_stage`. */
export async function connectCluster(request: ClusterConnectRequest): Promise<boolean> {
  try {
    await api.connectCluster(request)
    rememberPair(request)
    clusterStore.set((s) => ({ ...s, lastPair: request, error: '' }))
    ui.toast(`Connecting to ${request.peer_host}:${request.peer_port}…`, 'info')
    await refreshCluster()
    return true
  } catch (err) {
    ui.toast(messageOf(err, 'cluster connect failed'), 'error')
    return false
  }
}

export async function disconnectCluster(): Promise<boolean> {
  try {
    await api.disconnectCluster()
    ui.toast('Disconnecting the cluster head…', 'info')
    await refreshCluster()
    return true
  } catch (err) {
    ui.toast(messageOf(err, 'cluster disconnect failed'), 'error')
    return false
  }
}
