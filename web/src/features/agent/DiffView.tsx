// Unified diff, red/green, monospace and dense. Shared by the approval dialog and the
// tool timeline so a patch looks identical in both places.

import { useMemo } from 'react'

function tone(line: string): string {
  if (line.startsWith('+++') || line.startsWith('---') || line.startsWith('diff ')) {
    return 'text-[var(--text-tertiary)]'
  }
  if (line.startsWith('@@')) return 'text-[var(--chart-1)]'
  if (line.startsWith('+')) return 'bg-[var(--badge-exact-bg)] text-[var(--exact)]'
  if (line.startsWith('-')) return 'bg-[var(--badge-error-bg)] text-[var(--error-text)]'
  return 'text-[var(--text-secondary)]'
}

export function DiffView({
  diff,
  added,
  removed,
  maxHeight = 260,
}: {
  diff: string
  added: number
  removed: number
  maxHeight?: number
}) {
  const lines = useMemo(() => diff.replace(/\n$/, '').split('\n'), [diff])
  if (!diff.trim()) return null
  return (
    <div className="overflow-hidden rounded-[var(--radius-sm)] border border-[var(--border-subtle)] bg-[var(--bg-canvas)]">
      <div className="flex items-center gap-2 border-b border-[var(--border-subtle)] px-2 py-1">
        <span className="text-[10px] uppercase tracking-[0.06em] text-[var(--text-tertiary)]">diff</span>
        <span className="tnum text-[10px] text-[var(--exact)]">+{added}</span>
        <span className="tnum text-[10px] text-[var(--error-text)]">-{removed}</span>
      </div>
      <pre
        className="scroll-y overflow-x-auto font-mono text-[11px] leading-[1.5]"
        style={{ maxHeight }}
      >
        {lines.map((line, index) => (
          <div key={index} className={`whitespace-pre px-2 ${tone(line)}`}>
            {line.length > 0 ? line : ' '}
          </div>
        ))}
      </pre>
    </div>
  )
}
