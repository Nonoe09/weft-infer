// Rebuild a turn's tool timeline from the persisted transcript. The backend stores one
// `tool` message per call (with decision/duration in stats_json), so a reload or a session
// switch no longer loses the cards.

import type { AgentMessage, ToolDiff, ToolView } from '../../api/desktop'

interface ToolStats {
  decision?: string
  duration_ms?: number
  name?: string
  args_summary?: string
  status?: string
}

function parseStats(raw: string | undefined): ToolStats {
  if (!raw) return {}
  try {
    return JSON.parse(raw) as ToolStats
  } catch {
    return {}
  }
}

export function summarizeArgs(raw: string): string {
  try {
    const value = JSON.parse(raw) as Record<string, unknown>
    for (const key of ['path', 'command', 'query']) {
      if (typeof value[key] === 'string') return value[key] as string
    }
  } catch {
    // fall through to the raw preview
  }
  return raw.slice(0, 80)
}

function extractDiff(name: string, output: string): ToolDiff | null {
  if (name !== 'edit_file' && name !== 'write_file') return null
  const start = output.indexOf('--- ')
  if (start < 0) return null
  const diff = output.slice(start)
  const head = output.slice(0, start)
  const counts = head.match(/\(\+(\d+)\/-(\d+)\)/)
  const path = diff.match(/^--- a\/(.+)$/m)
  return {
    path: path ? path[1]!.trim() : '',
    diff,
    added: counts ? Number(counts[1]) : 0,
    removed: counts ? Number(counts[2]) : 0,
  }
}

export function toolsForMessage(messages: AgentMessage[], index: number): ToolView[] {
  const message = messages[index]
  if (!message || message.tool_calls.length === 0) return []
  const results = new Map<string, AgentMessage>()
  for (let cursor = index + 1; cursor < messages.length; cursor += 1) {
    const row = messages[cursor]
    if (!row || row.role !== 'tool') break
    results.set(row.tool_call_id, row)
  }
  return message.tool_calls.map((call) => {
    const row = results.get(call.id)
    const stats = parseStats(row?.stats_json)
    const output = row?.content ?? ''
    const name = stats.name ?? call.name
    return {
      id: call.id,
      name,
      args_summary: stats.args_summary ?? summarizeArgs(call.arguments),
      status: stats.status ?? (output.startsWith('[tool error]') ? 'error' : 'ok'),
      decision: stats.decision ?? 'recorded',
      output,
      diff: extractDiff(name, output),
      duration_ms: stats.duration_ms ?? 0,
    }
  })
}
