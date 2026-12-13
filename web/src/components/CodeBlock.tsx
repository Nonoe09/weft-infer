import { Check, Copy, ExternalLink } from 'lucide-react'
import { useState, type ReactNode } from 'react'

import { ui } from '../stores/ui'
import { highlight } from '../lib/highlight'

export function CopyButton({ text, label }: { text: string; label?: string }) {
  const [copied, setCopied] = useState(false)
  return (
    <button
      type="button"
      onClick={() => {
        void navigator.clipboard.writeText(text).then(() => {
          setCopied(true)
          window.setTimeout(() => setCopied(false), 1200)
        })
      }}
      className="inline-flex h-6 items-center gap-1 rounded-[4px] px-1.5 text-[10px] text-[var(--text-tertiary)] hover:bg-[var(--bg-hover)] hover:text-[var(--text-primary)]"
      title="Copy"
    >
      {copied ? <Check size={11} strokeWidth={1.5} /> : <Copy size={11} strokeWidth={1.5} />}
      {label ?? (copied ? 'copied' : 'copy')}
    </button>
  )
}

export function CodeBlock({
  language,
  code,
  previewable = false,
  children,
}: {
  language: string
  code: string
  previewable?: boolean
  children?: ReactNode
}) {
  const canPreview = previewable && (language === 'html' || language === 'svg')
  return (
    <div className="my-2 overflow-hidden rounded-[var(--radius-sm)] border border-[var(--border-subtle)] bg-[var(--bg-canvas)]">
      <div className="flex h-7 items-center justify-between border-b border-[var(--border-subtle)] bg-[var(--bg-elevated)] px-2">
        <span className="text-[10px] uppercase tracking-wider text-[var(--text-tertiary)]">
          {language || 'text'}
        </span>
        <span className="flex items-center gap-1">
          {canPreview ? (
            <button
              type="button"
              onClick={() => ui.openPreview({ language, source: code })}
              className="inline-flex h-6 items-center gap-1 rounded-[4px] px-1.5 text-[10px] text-[var(--text-tertiary)] hover:bg-[var(--bg-hover)] hover:text-[var(--text-primary)]"
            >
              <ExternalLink size={11} strokeWidth={1.5} />
              preview
            </button>
          ) : null}
          <CopyButton text={code} />
        </span>
      </div>
      <pre className="scroll-y max-h-[420px] overflow-x-auto p-3 text-[12px] leading-relaxed">
        <code
          className="font-mono"
          dangerouslySetInnerHTML={{ __html: highlight(code, language) }}
        />
      </pre>
      {children}
    </div>
  )
}
