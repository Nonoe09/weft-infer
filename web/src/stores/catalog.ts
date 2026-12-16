// Model catalogue + load/unload actions. Shared by the topbar quick switcher, the
// Models view, the Workspace empty state and Connect, so a single fetch feeds everyone
// and a load anywhere updates the whole console.

import { ApiError, api } from '../api/client'
import { weftConsole } from '../api/hostBridge'
import type { AdvisorReport, Health, LoadingInfo, LoadRequest, LocalModel } from '../api/types'
import { t } from '../i18n'
import { loadAdjustmentSummary } from '../lib/loadAdvice'
import { createStore } from './createStore'
import { refreshTelemetry } from './telemetry'
import { ui } from './ui'

export interface CatalogState {
  models: LocalModel[]
  /** Model ids from a plain `/v1/models`, used when the profile is not a Weft engine. */
  remote: string[]
  root: string
  report: AdvisorReport | null
  loading: boolean
  error: string
  busyModel: string
  hardwareError: string
  progress: LoadingInfo | null
  /** The last transport failure was a disconnected server, not an HTTP error. */
  offline: boolean
}

const EMPTY_CATALOG: CatalogState = {
  models: [],
  remote: [],
  root: '',
  report: null,
  loading: false,
  error: '',
  busyModel: '',
  hardwareError: '',
  progress: null,
  offline: false,
}

export const catalogStore = createStore<CatalogState>({ ...EMPTY_CATALOG })

let loadEpoch = 0

function shortName(path: string): string {
  return path.split(/[\\/]/).filter(Boolean).pop() ?? path
}

function sleep(ms: number): Promise<void> {
  return new Promise((resolve) => window.setTimeout(resolve, ms))
}

/** Forget a previous profile's catalogue before fetching the next one. */
export function resetCatalog(): void {
  loadEpoch += 1
  catalogStore.set(() => ({ ...EMPTY_CATALOG }))
}

/**
 * A generic endpoint only answers `/v1/models`: a flat id list, no paths or quantisation.
 * They are shaped like catalogue rows so the existing switcher can render them.
 */
export async function refreshRemoteModels(): Promise<boolean> {
  try {
    const ids = await api.models()
    catalogStore.set((s) => ({ ...s, remote: ids, models: [], loading: false, offline: false, error: '' }))
    return true
  } catch (err) {
    const offline = !(err instanceof ApiError)
    const message = err instanceof ApiError ? err.message : 'cannot list models'
    catalogStore.set((s) => ({ ...s, remote: [], models: [], loading: false, offline, error: offline ? '' : message }))
    return false
  }
}

export async function refreshCatalog(): Promise<boolean> {
  if (!weftConsole()) {
    return refreshRemoteModels()
  }
  catalogStore.set((s) => ({ ...s, loading: true, error: '' }))
  try {
    const response = await api.localModels()
    catalogStore.set((s) => ({
      ...s,
      models: response.data,
      root: response.root,
      loading: false,
      offline: false,
      error: '',
    }))
    return true
  } catch (err) {
    const offline = !(err instanceof ApiError)
    const message = err instanceof ApiError ? err.message : 'cannot list local models'
    catalogStore.set((s) => ({
      ...s,
      loading: false,
      offline,
      error: offline ? '' : message,
    }))
    return false
  }
}

export async function refreshHardware(): Promise<boolean> {
  try {
    const report: AdvisorReport = await api.recommend()
    catalogStore.set((s) => ({ ...s, report, hardwareError: '', offline: false }))
    return true
  } catch (err) {
    const offline = !(err instanceof ApiError)
    const message = err instanceof ApiError ? err.message : 'advisor unavailable'
    catalogStore.set((s) => ({ ...s, report: null, hardwareError: offline ? '' : message, offline }))
    return false
  }
}

export async function refreshAll(): Promise<void> {
  if (!weftConsole()) {
    await refreshRemoteModels()
    return
  }
  const [catalogOk, hardwareOk] = await Promise.all([refreshCatalog(), refreshHardware()])
  if (catalogOk || hardwareOk) {
    catalogStore.set((s) => ({ ...s, offline: false }))
  }
}

function failLoad(modelDir: string, knobs: Omit<LoadRequest, 'model_dir'>, message: string): void {
  catalogStore.set((s) => ({ ...s, busyModel: '', progress: null }))
  void refreshTelemetry()
  ui.toast(t('Load failed: {error}', { error: message }), 'error', {
    action: { label: t('Retry'), onClick: () => void loadModel(modelDir, knobs) },
    duration: 8000,
  })
}

function notifyLoaded(target: string, health: Health): void {
  const note = loadAdjustmentSummary(health)
  ui.toast(
    note ? t('Loaded {model} · {note}', { model: target, note }) : t('Loaded {model}', { model: target }),
    'success',
    {
      action: { label: t('Go to chat'), onClick: () => ui.setView('workspace') },
      duration: note ? 9000 : 7000,
    },
  )
}

async function pollLoad(
  epoch: number,
  modelDir: string,
  knobs: Omit<LoadRequest, 'model_dir'>,
  resolvedName: string,
): Promise<void> {
  const target = shortName(resolvedName || modelDir)
  while (epoch === loadEpoch && catalogStore.get().busyModel === modelDir) {
    try {
      const health = await api.health()
      if (epoch !== loadEpoch) return
      const lp = health.loading
      if (lp) {
        catalogStore.set((s) => ({
          ...s,
          progress: { ...lp, target_model: lp.target_model || target },
        }))
        if (lp.stage === 'error' || (!lp.active && lp.error)) {
          failLoad(modelDir, knobs, lp.error || t('load failed: {error}', { error: '' }))
          return
        }
        if (!lp.active && lp.stage === 'ready') {
          catalogStore.set((s) => ({ ...s, busyModel: '', progress: null }))
          await Promise.all([refreshCatalog(), refreshHardware(), refreshTelemetry()])
          notifyLoaded(target, health)
          return
        }
      } else if (health.model && (health.model === target || health.model === resolvedName)) {
        catalogStore.set((s) => ({ ...s, busyModel: '', progress: null }))
        await Promise.all([refreshCatalog(), refreshHardware(), refreshTelemetry()])
        notifyLoaded(target, health)
        return
      }
    } catch {
      // Transient health failures should not abort a running load; retry on the next tick.
    }
    await sleep(150)
  }
}

export async function loadModel(
  modelDir: string,
  knobs: Omit<LoadRequest, 'model_dir'> = {},
): Promise<boolean> {
  if (!weftConsole()) {
    ui.toast('this profile has no model manager; pick a model id instead', 'error')
    return false
  }
  if (catalogStore.get().busyModel) return false
  const epoch = ++loadEpoch
  const target = shortName(modelDir)
  catalogStore.set((s) => ({
    ...s,
    busyModel: modelDir,
    progress: {
      active: true,
      target_model: target,
      stage: 'unloading',
      progress: 0,
      elapsed_ms: 0,
      error: '',
    },
  }))
  try {
    const result = await api.loadModel({ model_dir: modelDir, ...knobs })
    const resolved = result.model_dir ?? result.model ?? modelDir
    void pollLoad(epoch, modelDir, knobs, resolved)
    return true
  } catch (err) {
    const message = err instanceof ApiError ? err.message : 'load failed'
    if (epoch === loadEpoch) failLoad(modelDir, knobs, message)
    return false
  }
}

export async function unloadModel(): Promise<boolean> {
  if (catalogStore.get().busyModel) return false
  catalogStore.set((s) => ({ ...s, busyModel: '__unload__' }))
  try {
    await api.unloadModel()
    ui.toast(t('Unloading'), 'info')
    for (let i = 0; i < 60; i += 1) {
      await sleep(150)
      const health = await api.health().catch(() => null)
      if (health?.loading && !health.loading.active) break
    }
    await refreshCatalog()
    await refreshTelemetry()
    return true
  } catch (err) {
    const message = err instanceof ApiError ? err.message : 'unload failed'
    ui.toast(message, 'error')
    return false
  } finally {
    catalogStore.set((s) => ({ ...s, busyModel: '' }))
  }
}
