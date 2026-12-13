import { Check, Copy, ExternalLink } from 'lucide-react'
import { useState, type ReactNode } from 'react'

import { ui } from '../stores/ui'
import { highlight } from '../lib/highlight'

/** `navigator.clipboard` needs a secure context; the console is often served over LAN HTTP. */
function legacyCopy(text: string): boolean {
  const area = document.createElement('textarea')
  area.value = text
  area.setAttribute('readonly', '')
  area.style.position = 'fixed'
  area.style.top = '-9999px'
  area.style.opacity = '0'
  document.body.appendChild(area)
  area.select()
  const ok = document.execCommand('copy')
  document.body.removeChild(area)
  return ok
}

export function CopyButton({ text, label }: { text: string; label?: string }) {
  const [copied, setCopied] = useState(false)
  const copy = async (): Promise<void> => {
    try {
      if (navigator.clipboard && window.isSecureContext) {
        await navigator.clipboard.writeText(text)
      } else if (!legacyCopy(text)) {
        throw new Error('copy rejected')
      }
      setCopied(true)
      window.setTimeout(() => setCopied(false), 1200)
    } catch {
      ui.toast('Copy failed — select the text manually', 'error')
    }
  }
  return (
    <button
      type="button"
      onClick={() => void copy()}
      className="inline-flex h-6 items-center gap-1 rounded-[4px] px-1.5 text-[10px] text-[var(--text-tertiary)] transition-colors hover:bg-[var(--bg-hover)] hover:text-[var(--text-primary)]"
      title={copied ? 'Copied' : 'Copy code'}
      aria-label={label ?? (copied ? 'Copied' : 'Copy code')}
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
    <div className="my-2 max-w-full min-w-0 overflow-hidden rounded-[var(--radius-sm)] border border-[var(--border-subtle)] bg-[var(--bg-canvas)]">
      <div className="flex h-7 items-center justify-between gap-2 border-b border-[var(--border-subtle)] bg-[var(--bg-elevated)] px-2">
        <span className="truncate text-[10px] tracking-[0.06em] uppercase text-[var(--text-tertiary)]">
          {language || 'text'}
        </span>
        <span className="flex flex-none items-center gap-1">
          {canPreview ? (
            <button
              type="button"
              onClick={() => ui.openPreview({ language, source: code })}
              title="Open in the preview drawer"
              aria-label="Preview rendered output"
              className="inline-flex h-6 items-center gap-1 rounded-[4px] px-1.5 text-[10px] text-[var(--text-tertiary)] transition-colors hover:bg-[var(--bg-hover)] hover:text-[var(--text-primary)]"
            >
              <ExternalLink size={11} strokeWidth={1.5} />
              preview
            </button>
          ) : null}
          <CopyButton text={code} />
        </span>
      </div>
      <pre className="scroll-y max-h-[420px] overflow-x-auto p-3 text-[12px] leading-[1.65]">
        <code
          className="font-mono"
          dangerouslySetInnerHTML={{ __html: highlight(code, language) }}
        />
      </pre>
      {children}
    </div>
  )
}
