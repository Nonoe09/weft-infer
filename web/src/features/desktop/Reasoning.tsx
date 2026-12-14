// The collapsible reasoning block. Collapsed by default once a turn ends, open while it
// streams, so a long `thinking` phase is visible without pushing the answer off screen.

import { ChevronRight } from 'lucide-react'
import { useEffect, useState } from 'react'

export function Reasoning({ text, live }: { text: string; live: boolean }) {
  const [open, setOpen] = useState(live)
  useEffect(() => {
    if (!live) setOpen(false)
  }, [live])
  return (
    <div className="mb-2 rounded-[var(--radius-sm)] border border-[var(--border-subtle)] bg-[var(--bg-elevated)]">
      <button
        type="button"
        onClick={() => setOpen((value) => !value)}
        aria-expanded={open}
        className="flex h-7 w-full items-center gap-1.5 px-2 text-[11px] text-[var(--text-secondary)]"
      >
        <ChevronRight
          size={12}
          strokeWidth={1.5}
          className="transition-transform"
          style={{ transform: open ? 'rotate(90deg)' : 'none' }}
        />
        reasoning
        {live ? <span className="pulse-dot ml-1 h-1 w-1 rounded-full bg-[var(--chart-1)]" /> : null}
      </button>
      {open ? (
        <pre className="scroll-y max-h-[220px] whitespace-pre-wrap border-t border-[var(--border-subtle)] px-2 py-1.5 font-mono text-[11px] leading-relaxed break-words text-[var(--text-secondary)]">
          {text}
        </pre>
      ) : null}
    </div>
  )
}
