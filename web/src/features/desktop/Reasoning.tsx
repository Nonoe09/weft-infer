// The collapsible reasoning block. Collapsed by default once a turn ends, open while it
// streams, so a long `thinking` phase is visible without pushing the answer off screen.

import { ChevronRight } from 'lucide-react'
import { useEffect, useState } from 'react'

import { useI18n } from '../../i18n'

export function Reasoning({ text, live }: { text: string; live: boolean }) {
  const { t } = useI18n()
  const [open, setOpen] = useState(live)
  useEffect(() => {
    if (!live) setOpen(false)
  }, [live])
  return (
    <div className="min-w-0">
      <button
        type="button"
        onClick={() => setOpen((value) => !value)}
        aria-expanded={open}
        className="loom-node-head"
      >
        <ChevronRight
          size={10}
          strokeWidth={1.8}
          className="text-[var(--text-tertiary)] transition-transform"
          style={{ transform: open ? 'rotate(90deg)' : 'none' }}
        />
        <span className="loom-node-title">{t('thread.reasoning')}</span>
        <span className="loom-node-target">{live ? t('thread.thinking') : ''}</span>
        {live ? <span className="pulse-dot h-1 w-1 rounded-full bg-[var(--amber)]" /> : null}
      </button>
      {open ? (
        <pre className="loom-node-body scroll-y max-h-[220px] whitespace-pre-wrap font-mono text-[10.5px] leading-relaxed break-words text-[var(--text-secondary)]">
          {text}
        </pre>
      ) : null}
    </div>
  )
}
