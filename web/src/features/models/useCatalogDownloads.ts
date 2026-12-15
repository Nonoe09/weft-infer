// Download job synchronisation: local desktop downloads arrive over Tauri events, remote
// engine downloads are polled from GET /v1/models/downloads, and cancel routes to the
// matching control domain (desktop downloader vs authenticated HTTP DELETE).

import { useCallback, useEffect, useRef, useState } from 'react'

import { api } from '../../api/client'
import type { CatalogView } from '../../api/desktop'
import { desktop, type DownloadProgress } from '../../api/desktop'
import { listenHost } from '../../api/hostBridge'
import type { RemoteDownloadTask } from '../../api/types'
import { refreshAll } from '../../stores/catalog'
import { caps } from '../../stores/desktop'

export interface CatalogJob {
  status: string
  done_bytes: number
  total_bytes: number
  speed_bps: number
  error: string
  filename?: string
  taskId?: string
  remote?: boolean
}

function localStatus(status: string): string {
  if (status === 'done') return 'done'
  if (status === 'canceled') return 'canceled'
  if (status === 'error') return 'error'
  if (status === 'paused') return 'paused'
  return 'downloading'
}

function remoteStatus(status: string): string {
  if (status === 'completed') return 'done'
  if (status === 'failed') return 'error'
  if (status === 'cancelled') return 'canceled'
  return status
}

export function toRemoteJob(task: RemoteDownloadTask): CatalogJob {
  return {
    status: remoteStatus(task.status),
    done_bytes: task.downloaded_bytes ?? task.done_bytes ?? 0,
    total_bytes: task.total_bytes,
    speed_bps: task.speed_bps,
    error: task.error ?? '',
    filename: task.filename,
    taskId: task.id,
    remote: true,
  }
}

export function useCatalogDownloads(
  scope: 'active_profile' | 'local_machine',
  view: CatalogView | null,
  onRefresh: () => void,
) {
  const [jobs, setJobs] = useState<Record<string, CatalogJob>>({})
  const viewRef = useRef(view)
  viewRef.current = view
  const refreshRef = useRef(onRefresh)
  refreshRef.current = onRefresh
  const previous = useRef<Record<string, string>>({})

  useEffect(() => {
    if (!caps.isDesktop) return
    let off = (): void => undefined
    void listenHost<DownloadProgress>('download:progress', (progress) => {
      const job: CatalogJob = {
        status: localStatus(progress.status),
        done_bytes: progress.done_bytes,
        total_bytes: progress.total_bytes,
        speed_bps: progress.speed_bps,
        error: progress.error,
        filename: progress.filename,
        remote: false,
      }
      setJobs((prev) => ({ ...prev, [progress.id]: job }))
      if (progress.status === 'done') void refreshAll()
    }).then((fn) => {
      off = fn
    })
    return () => off()
  }, [])

  useEffect(() => {
    if (scope !== 'active_profile') return
    let stopped = false
    let timer = 0
    const tick = async (): Promise<void> => {
      try {
        const response = await api.remoteDownloads()
        if (stopped) return
        const models = viewRef.current?.models ?? []
        const updates: Record<string, CatalogJob> = {}
        let completed = false
        for (const task of response.data) {
          const matched = models.find((model) => model.filename === task.filename)
          const key =
            task.model_id && models.some((model) => model.id === task.model_id)
              ? task.model_id
              : matched?.id ?? task.model_id ?? task.id
          updates[key] = toRemoteJob(task)
          const before = previous.current[task.id]
          if (task.status === 'completed' && before && before !== 'completed') completed = true
          previous.current[task.id] = task.status
        }
        setJobs((prev) => {
          const next: Record<string, CatalogJob> = {}
          for (const [key, job] of Object.entries(prev)) {
            if (!job.remote || updates[key]) next[key] = job
          }
          return { ...next, ...updates }
        })
        if (completed) refreshRef.current()
      } catch {
        // A transient engine restart must not blank the downloads panel.
      }
      if (!stopped) timer = window.setTimeout(() => void tick(), 500)
    }
    void tick()
    return () => {
      stopped = true
      window.clearTimeout(timer)
    }
  }, [scope])

  const trackRemoteTask = useCallback((task: RemoteDownloadTask) => {
    const models = viewRef.current?.models ?? []
    const matched = models.find((model) => model.filename === task.filename)
    const key =
      task.model_id && models.some((model) => model.id === task.model_id)
        ? task.model_id
        : matched?.id ?? task.model_id ?? task.id
    setJobs((prev) => ({ ...prev, [key]: toRemoteJob(task) }))
  }, [])

  const cancelJob = useCallback(
    async (id: string): Promise<void> => {
      const job = jobs[id]
      if (!job) return
      if (job.remote && job.taskId) {
        try {
          const task = await api.cancelRemoteDownload(job.taskId)
          setJobs((prev) => ({ ...prev, [id]: toRemoteJob(task) }))
        } catch {
          // The poll loop will reconcile the terminal state on the next tick.
        }
        return
      }
      if (caps.isDesktop) desktop.models.cancelDownload(id)
    },
    [jobs],
  )

  return { jobs, cancelJob, trackRemoteTask }
}
