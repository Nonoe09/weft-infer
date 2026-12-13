import { absoluteUrl } from './hostBridge'
import type {
  AdvisorReport,
  ChatRequest,
  ClusterInfo,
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
    headers: { 'Content-Type': 'application/json', ...(init?.headers ?? {}) },
  })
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
  telemetry: (signal?: AbortSignal): Promise<Telemetry> =>
    request<Telemetry>('/v1/system/telemetry', { signal }),

  recommend: (signal?: AbortSignal): Promise<AdvisorReport> =>
    request<AdvisorReport>('/v1/system/recommend', { signal }),

  cluster: (signal?: AbortSignal): Promise<ClusterInfo> =>
    request<ClusterInfo>('/v1/system/cluster', { signal }),

  localModels: (signal?: AbortSignal): Promise<LocalModelsResponse> =>
    request<LocalModelsResponse>('/v1/models/local', { signal }),

  loadModel: (body: LoadRequest): Promise<LoadResponse> =>
    request<LoadResponse>('/v1/models/load', { method: 'POST', body: JSON.stringify(body) }),

  unloadModel: (): Promise<UnloadResponse> =>
    request<UnloadResponse>('/v1/models/unload', { method: 'POST', body: '{}' }),

  /** Real, minimal round trip used by the Connect view probe. */
  probe: async (path: string, body: ChatRequest): Promise<ProbeResult> => {
    const started = performance.now()
    const response = await fetch(absoluteUrl(path), {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ ...body, stream: false, max_tokens: 1 }),
    })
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
