import { PanelRightClose } from 'lucide-react'
import { useMemo, useState } from 'react'

import { CopyButton } from '../../components/CodeBlock'
import { useStore } from '../../stores/createStore'
import { ui, uiStore } from '../../stores/ui'

/**
 * Live preview for `html`/`svg` code blocks. The iframe is sandboxed with
 * `allow-scripts` only: adding `allow-same-origin` would let generated markup reach the
 * console's storage and cookies, so it is deliberately absent.
 */
export function PreviewDrawer() {
  const { preview, previewOpen } = useStore(uiStore)
  const [mode, setMode] = useState<'rendered' | 'source'>('rendered')
  const documentText = useMemo(() => {
    if (!preview) return ''
    if (preview.language === 'svg') {
      return `<!doctype html><html><body style="margin:0;display:grid;place-items:center;height:100vh;background:#0b0b0c">${preview.source}</body></html>`
    }
    return preview.source
  }, [preview])

  if (!previewOpen || !preview) return null

  return (
    <aside className="fixed bottom-0 right-0 top-[var(--topbar-h)] z-30 flex w-[420px] flex-col border-l border-[var(--border-subtle)] bg-[var(--bg-surface)]">
      <div className="flex h-9 flex-none items-center gap-2 border-b border-[var(--border-subtle)] px-2">
        <span className="text-[11px] uppercase tracking-wider text-[var(--text-tertiary)]">
          preview · {preview.language}
        </span>
        <div className="ml-auto flex items-center gap-1">
          {(['rendered', 'source'] as const).map((value) => (
            <button
              key={value}
              type="button"
              onClick={() => setMode(value)}
              className={`h-6 rounded-[4px] px-2 text-[10px] uppercase ${
                mode === value
                  ? 'bg-[var(--bg-elevated)] text-[var(--text-primary)]'
                  : 'text-[var(--text-tertiary)] hover:text-[var(--text-primary)]'
              }`}
            >
              {value}
            </button>
          ))}
          <CopyButton text={documentText} label="copy" />
          <button
            type="button"
            aria-label="Close preview"
            onClick={() => ui.openPreview(null)}
            className="rounded-[4px] p-1 text-[var(--text-tertiary)] hover:bg-[var(--bg-hover)] hover:text-[var(--text-primary)]"
          >
            <PanelRightClose size={14} strokeWidth={1.5} />
          </button>
        </div>
      </div>
      {mode === 'rendered' ? (
        <iframe
          title="Generated preview"
          sandbox="allow-scripts"
          srcDoc={documentText}
          className="min-h-0 flex-1 border-0 bg-white"
        />
      ) : (
        <pre className="scroll-y min-h-0 flex-1 whitespace-pre-wrap p-3 font-mono text-[11px] text-[var(--text-secondary)]">
          {preview.source}
        </pre>
      )}
      <p className="flex-none border-t border-[var(--border-subtle)] px-2 py-1.5 text-[10px] text-[var(--text-tertiary)]">
        sandbox="allow-scripts" · no same-origin access
      </p>
    </aside>
  )
}
