// Compact document chip and a minimal read-only extracted-text preview.
import { FileText, X } from 'lucide-react'
import { useEffect, useState } from 'react'

import { desktop, type Attachment } from '../../api/desktop'
import { Modal } from '../../components/Modal'
import { useI18n } from '../../i18n'
import { useStore } from '../../stores/createStore'
import { desktopStore } from '../../stores/desktop'
import { shortBytes } from './mediaCache'


export function DocPreview({ item, open, onClose }: { item: Attachment; open: boolean; onClose: () => void }) {
  const { session } = useStore(desktopStore)
  const { t } = useI18n()
  const [text, setText] = useState('')
  const [error, setError] = useState('')
  const [loading, setLoading] = useState(false)

  useEffect(() => {
    if (!open) return
    let live = true
    setLoading(true)
    setError('')
    desktop.attachments
      .text(item.rel_path, session?.workspace_root || undefined)
      .then((value) => {
        if (live) setText(value)
      })
      .catch((err: unknown) => {
        if (live) setError(err instanceof Error ? err.message : String(err))
      })
      .finally(() => {
        if (live) setLoading(false)
      })
    return () => {
      live = false
    }
  }, [open, item.rel_path, session?.workspace_root])

  return (
    <Modal open={open} title={item.name} onClose={onClose} width={720}>
      <div className="mb-2 flex flex-wrap items-center gap-2 text-[10px] text-[var(--text-tertiary)]">
        <span className="rounded-full bg-[var(--bg-wash)] px-2 py-0.5">{item.mime}</span>
        {item.pages ? <span>{t('{n} pages', { n: item.pages })}</span> : null}
        {item.chars !== undefined ? <span>{t('{n} chars', { n: item.chars })}</span> : null}
        <span className="tnum">{shortBytes(item.bytes)}</span>
      </div>
      {loading ? (
        <p className="py-8 text-center text-[11px] text-[var(--text-tertiary)]">{t('Reading extracted text…')}</p>
      ) : error ? (
        <p className="text-[11px] text-[var(--error-text)]">{error}</p>
      ) : (
        <pre className="scroll-y max-h-[60vh] whitespace-pre-wrap font-mono text-[11px] leading-relaxed break-words text-[var(--text-secondary)]">
          {text || '—'}
        </pre>
      )}
    </Modal>
  )
}

export function DocChip({ item, onRemove }: { item: Attachment; onRemove?: (id: string) => void }) {
  const { t } = useI18n()
  const [open, setOpen] = useState(false)
  const ext = item.name.includes('.') ? item.name.split('.').pop()!.toUpperCase() : item.mime.split('/').pop()?.toUpperCase() || 'DOC'
  const meta = item.pages ? `${ext} · ${t('{n} pages', { n: item.pages })}` : `${ext}${item.bytes ? ` · ${shortBytes(item.bytes)}` : ''}`
  return (
    <>
      <span className="inline-flex max-w-[260px] items-center gap-1 rounded-[10px] border border-[var(--border-subtle)] bg-[var(--bg-wash)] py-1 pr-1 pl-2 text-[10px] text-[var(--text-secondary)]">
        <button type="button" onClick={() => setOpen(true)} className="flex min-w-0 items-center gap-1.5 text-left hover:text-[var(--text-primary)]">
          <FileText size={12} strokeWidth={1.7} className="flex-none text-[var(--accent)]" />
          <span className="flex min-w-0 flex-col">
            <span className="max-w-[190px] truncate text-[11px] text-[var(--text-primary)]">{item.name}</span>
            <span className="tnum text-[10px] text-[var(--text-tertiary)]">{meta}</span>
          </span>
        </button>
        {onRemove ? (
          <button
            type="button"
            onClick={() => onRemove(item.id)}
            className="ml-0.5 inline-flex h-4 w-4 flex-none items-center justify-center rounded-full text-[var(--text-tertiary)] hover:text-[var(--text-primary)]"
            aria-label={`Remove ${item.name}`}
          >
            <X size={9} />
          </button>
        ) : null}
      </span>
      <DocPreview item={item} open={open} onClose={() => setOpen(false)} />
    </>
  )
}
