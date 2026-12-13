import type { Session } from '../api/types'

export function downloadText(filename: string, mime: string, text: string): void {
  const blob = new Blob([text], { type: mime })
  const url = URL.createObjectURL(blob)
  const anchor = document.createElement('a')
  anchor.href = url
  anchor.download = filename
  anchor.click()
  URL.revokeObjectURL(url)
}

export function sessionMarkdown(session: Session): string {
  const lines: string[] = [`# ${session.title}`, '']
  lines.push(
    `- model params: temperature ${session.params.temperature}, top_p ${session.params.top_p}, max_tokens ${session.params.max_tokens}, priority ${session.params.priority}`,
  )
  if (session.params.system) {
    lines.push('', '## System', '', session.params.system)
  }
  for (const message of session.messages) {
    lines.push('', message.role === 'user' ? '## User' : '## Assistant', '')
    if (message.reasoning) {
      lines.push('<details><summary>reasoning</summary>', '', message.reasoning, '', '</details>', '')
    }
    lines.push(message.content || '_(empty)_')
    for (const call of message.toolCalls) {
      lines.push('', '```json', JSON.stringify({ name: call.name, arguments: call.arguments }, null, 2), '```')
    }
    if (message.receipt) {
      lines.push(
        '',
        `> ${message.receipt.ttft_ms.toFixed(1)} ms · ${message.receipt.tok_s.toFixed(1)} tok/s · radix ${message.receipt.radix_reused} · ${message.receipt.fidelity}`,
      )
    }
  }
  return `${lines.join('\n')}\n`
}

export function sessionJson(session: Session): string {
  return JSON.stringify(session, null, 2)
}
