// Setup snippets for the Connect page. They are generated from the real origin, the
// loaded model and whether `/v1/*` enforces a key, so a copy-paste either works or fails
// with a 401 the operator can fix — never with a placeholder that looks like a key.

import type { Priority } from '../../api/types'

export interface Tool {
  id: string
  name: string
  endpoint: string
  note: string
}

export const TOOLS: Tool[] = [
  { id: 'claude', name: 'Claude Code', endpoint: '/v1/messages', note: 'ANTHROPIC_BASE_URL' },
  { id: 'codex', name: 'Codex CLI', endpoint: '/v1/responses', note: 'OpenAI Responses API' },
  {
    id: 'cursor',
    name: 'Cursor / Cline',
    endpoint: '/v1/chat/completions',
    note: 'OpenAI-compatible base URL',
  },
  { id: 'curl', name: 'cURL', endpoint: '/v1/chat/completions', note: 'three protocols' },
]

/** Literal placeholder printed in the snippets; the server comparison is exact. */
export const KEY_PLACEHOLDER = '<YOUR_API_KEY>'

export function probeBody(
  tool: Tool,
  model: string,
  priority: Priority,
  maxTokens = 1,
): Record<string, unknown> {
  if (tool.endpoint === '/v1/responses') {
    return {
      model,
      input: 'hi',
      max_output_tokens: maxTokens,
      stream: false,
    }
  }
  if (tool.endpoint === '/v1/messages') {
    return {
      model,
      max_tokens: maxTokens,
      messages: [{ role: 'user', content: 'hi' }],
      stream: false,
    }
  }
  return {
    model,
    messages: [{ role: 'user', content: 'ping' }],
    stream: false,
    max_tokens: maxTokens,
    temperature: 0,
    top_p: 1,
    priority,
  }
}

function bearer(authRequired: boolean): string {
  return authRequired ? `  -H 'Authorization: Bearer ${KEY_PLACEHOLDER}' \\\n` : ''
}

function xApiKey(authRequired: boolean): string {
  return authRequired ? `  -H 'x-api-key: ${KEY_PLACEHOLDER}' \\\n` : ''
}

export function snippet(
  tool: Tool,
  origin: string,
  model: string,
  priority: Priority,
  authRequired: boolean,
): string {
  const payload = JSON.stringify(probeBody(tool, model, priority, 1))
  const claudePayload = JSON.stringify(probeBody(tool, model, priority, 64))
  const responsesPayload = JSON.stringify(probeBody(tool, model, priority, 64))
  const keyExport = authRequired
    ? `export ANTHROPIC_AUTH_TOKEN=${KEY_PLACEHOLDER}\n`
    : ''

  if (tool.id === 'claude') {
    return `export ANTHROPIC_BASE_URL=${origin}
${keyExport}claude -p "hello"

# raw
curl -s ${origin}/v1/messages \\
  -H 'content-type: application/json' \\
${xApiKey(authRequired)}  -d '${claudePayload}'`
  }

  if (tool.id === 'codex') {
    const apiKey = authRequired ? `export OPENAI_API_KEY=${KEY_PLACEHOLDER}\n` : ''
    return `export OPENAI_BASE_URL=${origin}/v1
${apiKey}
curl -s ${origin}/v1/responses \\
  -H 'content-type: application/json' \\
${bearer(authRequired)}  -d '${responsesPayload}'`
  }

  if (tool.id === 'curl') {
    return `# chat (OpenAI)
curl -s ${origin}/v1/chat/completions \\
  -H 'content-type: application/json' \\
${bearer(authRequired)}  -d '${payload}'

# anthropic
curl -s ${origin}/v1/messages \\
  -H 'content-type: application/json' \\
${xApiKey(authRequired)}  -d '${claudePayload}'

# responses
curl -s ${origin}/v1/responses \\
  -H 'content-type: application/json' \\
${bearer(authRequired)}  -d '${responsesPayload}'`
  }

  const apiKey = authRequired ? KEY_PLACEHOLDER : 'none required'
  return `base_url = ${origin}/v1
api_key  = ${apiKey}
model    = ${model}

curl -s ${origin}${tool.endpoint} \\
  -H 'content-type: application/json' \\
${bearer(authRequired)}  -d '${payload}'`
}
