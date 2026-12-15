import { authHeaders } from './auth'
import { absoluteUrl, invokeHost, isDesktopShell } from './hostBridge'
import type {
  AdvisorReport,
  ClusterConnectRequest,
  ClusterConnectResponse,
  ClusterDisconnectResponse,
  ClusterInfo,
  Health,
  LoadRequest,
  LoadResponse,
  LocalModelsResponse,
  RemoteDownloadRequest,
  RemoteDownloadsResponse,
  RemoteDownloadTask,
  Telemetry,
  UnloadResponse,
} from './types'

interface ProxyEnvelope {
  status: number
  headers: Record<string, string>
  body: string
}

let lastProfileHint = 0

/** At most one profile-manager pop-up per 30 s, so a flapping host cannot spam it. */
function hintProfiles(reason: string): void {
  const now = Date.now()
  if (now - lastProfileHint < 30_000) return
  lastProfileHint = now
  window.dispatchEvent(new CustomEvent('weft:open-profiles', { detail: { reason } }))
}

function headerRecord(raw: HeadersInit | undefined): Record<string, string> {  const out: Record<string, string> = {}
  if (!raw) return out
  if (raw instanceof Headers) raw.forEach((value, key) => (out[key] = value))
  else if (Array.isArray(raw)) raw.forEach(([key, value]) => (out[key] = value))
  else
    Object.entries(raw).forEach(([key, value]) => {
      if (typeof value === 'string') out[key] = value
    })
  return out
}

/**
 * One transport for both modes. In a browser this is a plain fetch; in the desktop shell
 * it goes through the Rust proxy, which attaches the active profile's key. The key never
 * becomes visible to JavaScript.
 */
async function transport(path: string, init?: RequestInit): Promise<Response> {
  if (!isDesktopShell()) return fetch(absoluteUrl(path), init)
  const method = (init?.method ?? 'GET').toUpperCase()
  const headers = headerRecord(init?.headers)
  let body: unknown = null
  if (typeof init?.body === 'string' && init.body.length > 0) {
    try {
      body = JSON.parse(init.body)
    } catch {
      body = init.body
    }
  }
  try {
    const envelope = await invokeHost<ProxyEnvelope>('profile_http_request', {
      method,
      path,
      headers,
      body,
    })
    const responseHeaders = new Headers()
    for (const [key, value] of Object.entries(envelope.headers)) responseHeaders.set(key, value)
    if (!responseHeaders.has('content-type')) responseHeaders.set('content-type', 'application/json')
    const nullBody = envelope.status === 204 || envelope.status === 205 || envelope.status === 304
    return new Response(nullBody ? null : envelope.body, {
      status: envelope.status,
      headers: responseHeaders,
    })
  } catch (error) {
    const message = error instanceof Error ? error.message : String(error)
    const lower = message.toLowerCase()
    if (lower.includes('active profile')) hintProfiles('missing-profile')
    else if (lower.includes('profile request failed') || lower.includes('error sending request')) {
      hintProfiles('unreachable')
    }
    throw error
  }
}

export class ApiError extends Error {
  readonly status: number

  constructor(status: number, message: string) {
    super(message)
    this.name = 'ApiError'
    this.status = status
  }
}

/**
 * One observer for `401 Unauthorized` on any `/v1/*` call. The auth store subscribes to
 * it so a rejected key pauses the telemetry timer and opens the key prompt instead of
 * letting a 1 s poll loop hammer the server.
 */
let unauthorizedHandler: (() => void) | null = null

export function setUnauthorizedHandler(handler: (() => void) | null): void {
  unauthorizedHandler = handler
}

/** Used by the SSE transport too, so a 401 on a stream also pauses polling. */
export function reportStatus(status: number): void {
  if (status === 401) unauthorizedHandler?.()
}

const noteStatus = reportStatus

interface ErrorBody {
  error?: { message?: string; type?: string }
}

function messageOf(body: unknown, fallback: string): string {
  if (typeof body === 'object' && body !== null) {
    const typed = body as ErrorBody
    const msg = typed.error?.message
    if (typeof msg === 'string' && msg.length > 0) return msg
  }
  return fallback
}

interface ParsedBody {
  ok: boolean
  body: unknown
  text: string
}

async function readJson(response: Response): Promise<ParsedBody> {
  const text = await response.text()
  if (text.length === 0) return { ok: true, body: null, text }
  try {
    return { ok: true, body: JSON.parse(text) as unknown, text }
  } catch {
    // A malformed payload must surface as an error, never be handed to the UI as data.
    return { ok: false, body: null, text }
  }
}

async function request<T>(path: string, init?: RequestInit): Promise<T> {
  const response = await transport(path, {
    ...init,
    headers: {
      'Content-Type': 'application/json',
      ...authHeaders(),
      ...(init?.headers ?? {}),
    },
  })
  noteStatus(response.status)
  const parsed = await readJson(response)
  if (!response.ok) {
    throw new ApiError(response.status, messageOf(parsed.body, `HTTP ${response.status}`))
  }
  if (!parsed.ok) {
    throw new ApiError(response.status, `malformed JSON from ${path}: ${parsed.text.slice(0, 160)}`)
  }
  return parsed.body as T
}

export const api = {
  /** Public probe: tells the console whether `/v1/*` needs a key. Never 401s. */
  health: (signal?: AbortSignal): Promise<Health> => request<Health>('/health', { signal }),

  /**
   * Validates a candidate key against a real protected endpoint without touching the
   * stored key or the 401 observer, so a wrong guess stays inside the prompt.
   */
  verifyKey: async (key: string): Promise<{ ok: boolean; status: number }> => {
    try {
      const response = await transport('/v1/system/telemetry', {
        headers: { Accept: 'application/json', Authorization: `Bearer ${key}` },
      })
      return { ok: response.status === 200, status: response.status }
    } catch {
      return { ok: false, status: 0 }
    }
  },

  telemetry: (signal?: AbortSignal): Promise<Telemetry> =>
    request<Telemetry>('/v1/system/telemetry', { signal }),

  recommend: (signal?: AbortSignal): Promise<AdvisorReport> =>
    request<AdvisorReport>('/v1/system/recommend', { signal }),

  cluster: (signal?: AbortSignal): Promise<ClusterInfo> =>
    request<ClusterInfo>('/v1/system/cluster', { signal }),

  connectCluster: (body: ClusterConnectRequest): Promise<ClusterConnectResponse> =>
    request<ClusterConnectResponse>('/v1/cluster/connect', {
      method: 'POST',
      body: JSON.stringify(body),
    }),

  disconnectCluster: (): Promise<ClusterDisconnectResponse> =>
    request<ClusterDisconnectResponse>('/v1/cluster/disconnect', {
      method: 'POST',
      body: '{}',
    }),

  /** Plain `/v1/models`: the only model route a non-Weft endpoint is guaranteed to have. */
  models: async (signal?: AbortSignal): Promise<string[]> => {
    const body = await request<{ data?: Array<{ id?: string }> }>('/v1/models', { signal })
    return (body.data ?? []).map((entry) => entry.id ?? '').filter((id) => id.length > 0)
  },

  localModels: (signal?: AbortSignal): Promise<LocalModelsResponse> =>
    request<LocalModelsResponse>('/v1/models/local', { signal }),

  remoteDownloads: (signal?: AbortSignal): Promise<RemoteDownloadsResponse> =>
    request<RemoteDownloadsResponse>('/v1/models/downloads', { signal }),

  startRemoteDownload: (body: RemoteDownloadRequest): Promise<RemoteDownloadTask> =>
    request<RemoteDownloadTask>('/v1/models/download', {
      method: 'POST',
      body: JSON.stringify(body),
    }),

  cancelRemoteDownload: (id: string): Promise<RemoteDownloadTask> =>
    request<RemoteDownloadTask>(`/v1/models/downloads/${encodeURIComponent(id)}`, {
      method: 'DELETE',
    }),

  loadModel: (body: LoadRequest): Promise<LoadResponse> =>
    request<LoadResponse>('/v1/models/load', { method: 'POST', body: JSON.stringify(body) }),

  unloadModel: (): Promise<UnloadResponse> =>
    request<UnloadResponse>('/v1/models/unload', { method: 'POST', body: '{}' }),

  /** Real, minimal round trip used by the Connect view probe (uses the stored key). */
  probe: async (path: string, body: Record<string, unknown>): Promise<ProbeResult> => {
    const started = performance.now()
    const response = await transport(path, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json', ...authHeaders() },
      body: JSON.stringify(body),
    })
    noteStatus(response.status)
    const text = await response.text()
    return {
      ok: response.ok,
      status: response.status,
      latencyMs: performance.now() - started,
      fidelity: response.headers.get('X-Weft-Fidelity') ?? '',
      priority: response.headers.get('X-Weft-Priority') ?? '',
      body: text.slice(0, 400),
    }
  },
}

export interface ProbeResult {
  ok: boolean
  status: number
  latencyMs: number
  fidelity: string
  priority: string
  body: string
}
