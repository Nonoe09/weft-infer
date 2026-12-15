// Full-window file drop target: shows a calm Loom overlay while files are dragged over
// the workbench and routes the drop through the same attachment intake as the dock.
import { Upload } from 'lucide-react'
import { useEffect, useRef, useState } from 'react'

import { WeftMark } from '../../components/WeftMark'
import { useI18n } from '../../i18n'

function hasFiles(event: DragEvent): boolean {
  const types = event.dataTransfer?.types
  if (!types) return false
  return Array.from(types).includes('Files')
}

export function DropOverlay() {
  const { t } = useI18n()
  const [active, setActive] = useState(false)
  const depth = useRef(0)

  useEffect(() => {
    const enter = (event: DragEvent): void => {
      if (!hasFiles(event)) return
      event.preventDefault()
      depth.current += 1
      setActive(true)
    }
    const over = (event: DragEvent): void => {
      if (!hasFiles(event)) return
      event.preventDefault()
      if (event.dataTransfer) event.dataTransfer.dropEffect = 'copy'
    }
    const leave = (event: DragEvent): void => {
      if (!hasFiles(event)) return
      depth.current = Math.max(0, depth.current - 1)
      if (depth.current === 0) setActive(false)
    }
    const drop = (event: DragEvent): void => {
      if (!hasFiles(event)) return
      depth.current = 0
      setActive(false)
      if (event.defaultPrevented) return
      event.preventDefault()
      const files = Array.from(event.dataTransfer?.files ?? [])
      if (files.length > 0) {
        window.dispatchEvent(new CustomEvent<File[]>('weft:attach-files', { detail: files }))
      }
    }
    window.addEventListener('dragenter', enter)
    window.addEventListener('dragover', over)
    window.addEventListener('dragleave', leave)
    window.addEventListener('drop', drop)
    return () => {
      window.removeEventListener('dragenter', enter)
      window.removeEventListener('dragover', over)
      window.removeEventListener('dragleave', leave)
      window.removeEventListener('drop', drop)
    }
  }, [])

  if (!active) return null
  return (
    <div
      data-testid="drop-overlay"
      className="pointer-events-none fixed inset-0 z-[70] flex items-center justify-center bg-black/35 p-4 backdrop-blur-[2px]"
    >
      <div className="flex max-w-[360px] flex-col items-center gap-2 rounded-[var(--radius-lg)] border border-[var(--border-strong)] bg-[var(--bg-surface)] px-6 py-5 text-center shadow-[var(--shadow-overlay)]">
        <span className="text-[var(--accent)]">
          <WeftMark size={30} />
        </span>
        <p className="flex items-center gap-1.5 text-[13px] font-medium text-[var(--text-primary)]">
          <Upload size={13} strokeWidth={1.7} />
          {t('Drop files to attach')}
        </p>
        <p className="text-[11px] leading-relaxed text-[var(--text-secondary)]">
          {t('Images, PDFs and text/code documents')}
        </p>
      </div>
    </div>
  )
}
