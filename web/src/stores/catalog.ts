// Model catalogue + load/unload actions. Shared by the topbar quick switcher, the
// Models view, the Workspace empty state and Connect, so a single fetch feeds everyone
// and a load anywhere updates the whole console.

import { ApiError, api } from '../api/client'
import type { AdvisorReport, AdvisorReport as Report, LoadRequest, LocalModel } from '../api/types'
import { createStore } from './createStore'
import { refreshTelemetry } from './telemetry'
import { ui } from './ui'

export interface CatalogState {
  models: LocalModel[]
  root: string
  report: Report | null
  loading: boolean
  error: string
  busyModel: string
  hardwareError: string
}

export const catalogStore = createStore<CatalogState>({
  models: [],
  root: '',
  report: null,
  loading: false,
  error: '',
  busyModel: '',
  hardwareError: '',
})

/** Forget a previous profile's catalogue before fetching the next one. */
export function resetCatalog(): void {
  catalogStore.set(() => ({
    models: [],
    root: '',
    report: null,
    loading: false,
    error: '',
    busyModel: '',
    hardwareError: '',
  }))
}

export async function refreshCatalog(): Promise<void> {
  catalogStore.set((s) => ({ ...s, loading: true, error: '' }))
  try {
    const response = await api.localModels()
    catalogStore.set((s) => ({
      ...s,
      models: response.data,
      root: response.root,
      loading: false,
    }))
  } catch (err) {
    const message = err instanceof ApiError ? err.message : 'cannot list local models'
    catalogStore.set((s) => ({ ...s, loading: false, error: message }))
  }
}

export async function refreshHardware(): Promise<void> {
  try {
    const report: AdvisorReport = await api.recommend()
    catalogStore.set((s) => ({ ...s, report, hardwareError: '' }))
  } catch (err) {
    const message = err instanceof ApiError ? err.message : 'advisor unavailable'
    catalogStore.set((s) => ({ ...s, report: null, hardwareError: message }))
  }
}

export async function refreshAll(): Promise<void> {
  await Promise.all([refreshCatalog(), refreshHardware()])
}

export async function loadModel(
  modelDir: string,
  knobs: Omit<LoadRequest, 'model_dir'> = {},
): Promise<boolean> {
  catalogStore.set((s) => ({ ...s, busyModel: modelDir }))
  try {
    const result = await api.loadModel({ model_dir: modelDir, ...knobs })
    ui.toast(`Loading ${result.model_dir ?? result.model ?? modelDir}…`, 'info')
    await refreshCatalog()
    await refreshTelemetry()
    return true
  } catch (err) {
    const message = err instanceof ApiError ? err.message : 'load failed'
    ui.toast(message, 'error')
    return false
  } finally {
    catalogStore.set((s) => ({ ...s, busyModel: '' }))
  }
}

export async function unloadModel(): Promise<boolean> {
  catalogStore.set((s) => ({ ...s, busyModel: '__unload__' }))
  try {
    await api.unloadModel()
    ui.toast('Unloading…', 'info')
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
