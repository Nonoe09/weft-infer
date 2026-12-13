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
  const { preview, previewOpen, theme } = useStore(uiStore)
  const [mode, setMode] = useState<'rendered' | 'source'>('rendered')
  const documentText = useMemo(() => {
    if (!preview) return ''
    if (preview.language === 'svg') {
      const canvas = theme === 'light' ? '#ffffff' : '#0b0b0c'
      return `<!doctype html><html><body style="margin:0;display:grid;place-items:center;height:100vh;background:${canvas}">${preview.source}</body></html>`
    }
    return preview.source
  }, [preview, theme])

  if (!previewOpen || !preview) return null

  return (
    <aside
      aria-label="Live preview"
      className="fixed top-[var(--topbar-h)] right-0 bottom-0 z-30 flex w-full flex-col border-l border-[var(--border-subtle)] bg-[var(--bg-surface)] xl:static xl:h-full xl:min-h-0 xl:w-[420px] xl:max-w-[42vw] xl:flex-none"
    >
      <div className="scroll-x flex h-9 flex-none items-center gap-2 border-b border-[var(--border-subtle)] px-2">
        <span className="truncate text-[11px] tracking-[0.06em] uppercase text-[var(--text-tertiary)]">
          preview · {preview.language}
        </span>
        <div className="ml-auto flex flex-none items-center gap-1">
          <div className="flex items-center rounded-[4px] border border-[var(--border-subtle)] p-0.5">
            {(['rendered', 'source'] as const).map((value) => (
              <button
                key={value}
                type="button"
                onClick={() => setMode(value)}
                aria-pressed={mode === value}
                title={`Show ${value}`}
                className={`h-5 rounded-[3px] px-2 text-[10px] uppercase transition-colors ${
                  mode === value
                    ? 'bg-[var(--bg-elevated)] text-[var(--text-primary)]'
                    : 'text-[var(--text-tertiary)] hover:text-[var(--text-primary)]'
                }`}
              >
                {value}
              </button>
            ))}
          </div>
          <CopyButton text={documentText} label="copy" />
          <button
            type="button"
            aria-label="Close preview"
            title="Close preview"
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
        <pre className="scroll-y min-h-0 flex-1 p-3 font-mono text-[11px] whitespace-pre-wrap break-words text-[var(--text-secondary)]">
          {preview.source}
        </pre>
      )}
      <p className="flex-none border-t border-[var(--border-subtle)] px-2 py-1.5 text-[10px] text-[var(--text-tertiary)]">
        sandbox="allow-scripts" · no same-origin access
      </p>
    </aside>
  )
}
