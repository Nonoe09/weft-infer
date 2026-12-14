// Media jobs and providers for the desktop shell.
//
// The queue lives in Rust; this store is only a projection. `media:job_update` carries
// every state change (including throttled progress), so the UI never polls.

import { desktop, type MediaJob, type MediaProvider } from '../api/desktop'
import { caps } from './desktop'
import { listenHost } from '../api/hostBridge'
import { createStore, useStore } from './createStore'

export interface MediaState {
  providers: MediaProvider[]
  /** Jobs per session, newest first. */
  jobs: Record<string, MediaJob[]>
  error: string
}

export const mediaStore = createStore<MediaState>({ providers: [], jobs: {}, error: '' })

export function useMedia(): MediaState {
  return useStore(mediaStore)
}

/** The active session's jobs; a stable empty array keeps renders cheap. */
const NONE: MediaJob[] = []

export function useSessionJobs(sessionId: string): MediaJob[] {
  const state = useStore(mediaStore)
  return state.jobs[sessionId] ?? NONE
}

export async function refreshProviders(): Promise<void> {
  if (!caps.localMedia) return
  try {
    const providers = await desktop.media.providers()
    mediaStore.set((state) => ({ ...state, providers, error: '' }))
  } catch (error) {
    mediaStore.set((state) => ({ ...state, error: describe(error) }))
  }
}

export async function refreshJobs(sessionId: string): Promise<void> {
  if (!caps.localMedia || !sessionId) return
  try {
    const jobs = await desktop.media.jobs(sessionId)
    merge(sessionId, jobs)
  } catch (error) {
    mediaStore.set((state) => ({ ...state, error: describe(error) }))
  }
}

function merge(sessionId: string, jobs: MediaJob[]): void {
  mediaStore.set((state) => {
    const current = state.jobs[sessionId] ?? []
    const byId = new Map(current.map((job) => [job.id, job]))
    for (const job of jobs) byId.set(job.id, job)
    const next = Array.from(byId.values()).sort((a, b) => b.created_at - a.created_at)
    return { ...state, jobs: { ...state.jobs, [sessionId]: next } }
  })
}

/** Apply one pushed update, keeping the list ordered by creation time. */
export function applyJob(job: MediaJob): void {
  mediaStore.set((state) => {
    const current = state.jobs[job.session_id] ?? []
    const next = current.some((entry) => entry.id === job.id)
      ? current.map((entry) => (entry.id === job.id ? { ...entry, ...job } : entry))
      : [job, ...current]
    return { ...state, jobs: { ...state.jobs, [job.session_id]: next } }
  })
}

export async function cancelJob(jobId: string): Promise<void> {
  try {
    await desktop.media.cancel(jobId)
  } catch (error) {
    mediaStore.set((state) => ({ ...state, error: describe(error) }))
  }
}

/** Kick a manual generation from the Media dialog's prompt box. */
export async function generate(sessionId: string, kind: 'image' | 'video', prompt: string): Promise<void> {
  try {
    applyJob(await desktop.media.generate(sessionId, kind, prompt))
  } catch (error) {
    mediaStore.set((state) => ({ ...state, error: describe(error) }))
  }
}

export async function saveProvider(
  input: Parameters<typeof desktop.media.saveProvider>[0],
): Promise<boolean> {
  try {
    await desktop.media.saveProvider(input)
    await refreshProviders()
    return true
  } catch (error) {
    mediaStore.set((state) => ({ ...state, error: describe(error) }))
    return false
  }
}

export async function removeProvider(id: string): Promise<void> {
  try {
    await desktop.media.removeProvider(id)
    await refreshProviders()
  } catch (error) {
    mediaStore.set((state) => ({ ...state, error: describe(error) }))
  }
}

let attached = false

export async function attachMedia(): Promise<void> {
  if (!caps.localMedia || attached) return
  attached = true
  try {
    await listenHost<MediaJob>('media:job_update', (job) => {
      if (job && typeof job.id === 'string') applyJob(job)
    })
  } catch {
    // The agent bridge reports its own failure; a missing media stream only means the
    // progress bar stays at its last known value, so this is not worth a second banner.
    attached = false
  }
}

function describe(error: unknown): string {
  return error instanceof Error ? error.message : String(error)
}
