import { authHeaders } from './auth'
import { absoluteUrl } from './hostBridge'
import type {
  AdvisorReport,
  ChatRequest,
  ClusterConnectRequest,
  ClusterConnectResponse,
  ClusterDisconnectResponse,
  ClusterInfo,
  Health,
  LoadRequest,
  LoadResponse,
  LocalModelsResponse,
  Telemetry,
  UnloadResponse,
} from './types'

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
  const response = await fetch(absoluteUrl(path), {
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
      const response = await fetch(absoluteUrl('/v1/system/telemetry'), {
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

  localModels: (signal?: AbortSignal): Promise<LocalModelsResponse> =>
    request<LocalModelsResponse>('/v1/models/local', { signal }),

  loadModel: (body: LoadRequest): Promise<LoadResponse> =>
    request<LoadResponse>('/v1/models/load', { method: 'POST', body: JSON.stringify(body) }),

  unloadModel: (): Promise<UnloadResponse> =>
    request<UnloadResponse>('/v1/models/unload', { method: 'POST', body: '{}' }),

  /** Real, minimal round trip used by the Connect view probe (uses the stored key). */
  probe: async (path: string, body: ChatRequest): Promise<ProbeResult> => {
    const started = performance.now()
    const response = await fetch(absoluteUrl(path), {
      method: 'POST',
      headers: { 'Content-Type': 'application/json', ...authHeaders() },
      body: JSON.stringify({ ...body, stream: false, max_tokens: 1 }),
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
