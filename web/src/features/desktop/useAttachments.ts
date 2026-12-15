// Attachment intake: images (paste/pick/drop), PDFs and UTF-8 text/code documents.
// Validation is duplicated in Rust so the webview can never bypass a limit.

import { useCallback, useRef, useState, type ClipboardEvent } from 'react'

import { desktop, type Attachment } from '../../api/desktop'
import { t } from '../../i18n'
import { caps } from '../../stores/desktop'
import { ui } from '../../stores/ui'

export const MAX_IMAGES = 6
export const MAX_ATTACHMENTS = 6
const MAX_IMAGE_BYTES = 20 * 1024 * 1024
const MAX_PDF_BYTES = 25 * 1024 * 1024
const MAX_TEXT_BYTES = 5 * 1024 * 1024

export const TEXT_EXTENSIONS = [
  'txt', 'md', 'markdown', 'json', 'csv', 'tsv', 'yaml', 'yml', 'toml', 'xml', 'html', 'css',
  'js', 'ts', 'tsx', 'jsx', 'py', 'rs', 'go', 'java', 'c', 'cpp', 'h', 'hpp', 'sh', 'sql', 'log',
  'tex',
]
const IMAGE_EXTENSIONS = ['png', 'jpg', 'jpeg', 'webp', 'gif', 'avif']
export const ATTACH_ACCEPT = `image/png,image/jpeg,image/webp,image/gif,application/pdf,.pdf,${TEXT_EXTENSIONS.map((e) => `.${e}`).join(',')}`

function extOf(name: string): string {
  return name.includes('.') ? name.split('.').pop()!.toLowerCase() : ''
}

function isImage(file: File): boolean {
  return file.type.startsWith('image/') || IMAGE_EXTENSIONS.includes(extOf(file.name))
}

function isDocument(file: File): boolean {
  const ext = extOf(file.name)
  return ext === 'pdf' || TEXT_EXTENSIONS.includes(ext)
}

function describe(error: unknown): string {
  return error instanceof Error ? error.message : String(error)
}

function readAsDataUrl(file: File): Promise<string> {
  return new Promise((resolve, reject) => {
    const reader = new FileReader()
    reader.onload = () => resolve(String(reader.result ?? ''))
    reader.onerror = () => reject(new Error(`could not read ${file.name}`))
    reader.readAsDataURL(file)
  })
}

async function normaliseImage(file: File): Promise<{ data: string; name: string }> {
  const ext = extOf(file.name)
  const convert = ['webp', 'avif'].includes(ext) || ['image/webp', 'image/avif'].includes(file.type)
  if (!convert) return { data: await readAsDataUrl(file), name: file.name }
  const objectUrl = URL.createObjectURL(file)
  try {
    const image = await new Promise<HTMLImageElement>((resolve, reject) => {
      const img = new Image()
      img.onload = () => resolve(img)
      img.onerror = () => reject(new Error(`could not decode ${file.name}`))
      img.src = objectUrl
    })
    const canvas = document.createElement('canvas')
    canvas.width = image.naturalWidth
    canvas.height = image.naturalHeight
    const ctx = canvas.getContext('2d')
    if (!ctx) throw new Error('canvas is unavailable')
    ctx.drawImage(image, 0, 0)
    return { data: canvas.toDataURL('image/png'), name: file.name.replace(/\.(webp|avif)$/i, '.png') }
  } finally {
    URL.revokeObjectURL(objectUrl)
  }
}

export interface AttachmentIntake {
  items: Attachment[]
  error: string
  busy: boolean
  canAttach: boolean
  add: (files: File[]) => Promise<void>
  remove: (id: string) => void
  clear: () => void
}

export function useAttachments(sessionId: string | undefined): AttachmentIntake {
  const [items, setItems] = useState<Attachment[]>([])
  const [error, setError] = useState('')
  const [busy, setBusy] = useState(false)
  const lock = useRef(false)
  const canAttach = caps.localMedia && Boolean(sessionId)
  const fail = useCallback((message: string): void => {
    setError(message)
    ui.toast(message, 'error')
  }, [])

  const add = useCallback(
    async (files: File[]) => {
      if (!sessionId || lock.current) return
      const supported = files.filter((file) => isImage(file) || isDocument(file))
      if (supported.length === 0) {
        fail(t('Only images, PDFs and text/code documents can be attached.'))
        return
      }
      const room = MAX_ATTACHMENTS - items.length
      if (room <= 0) {
        fail(t('Up to {n} attachments per message.', { n: MAX_ATTACHMENTS }))
        return
      }
      lock.current = true
      setBusy(true)
      setError('')
      const accepted: Attachment[] = []
      try {
        for (const file of supported.slice(0, room)) {
          const image = isImage(file)
          const limit = image ? MAX_IMAGE_BYTES : extOf(file.name) === 'pdf' ? MAX_PDF_BYTES : MAX_TEXT_BYTES
          if (file.size > limit) {
            fail(t('{name} is larger than {n} MB', { name: file.name, n: Math.round(limit / (1024 * 1024)) }))
            continue
          }
          try {
            const payload = image ? await normaliseImage(file) : { data: await readAsDataUrl(file), name: file.name }
            accepted.push(await desktop.attachments.saveFile(sessionId, payload.data, undefined, payload.name))
          } catch (err) {
            fail(t('Attachment failed: {error}', { error: describe(err) }))
          }
        }
        if (accepted.length > 0) setItems((current) => [...current, ...accepted])
        if (supported.length > room) {
          fail(t('Up to {n} attachments per message.', { n: MAX_ATTACHMENTS }))
        }
      } finally {
        lock.current = false
        setBusy(false)
      }
    },
    [fail, items.length, sessionId],
  )

  const remove = useCallback((id: string) => {
    setItems((current) => current.filter((item) => item.id !== id))
  }, [])

  const clear = useCallback(() => {
    setItems([])
    setError('')
  }, [])

  return { items, error, busy, canAttach, add, remove, clear }
}

export function clipboardImages(event: ClipboardEvent): File[] {
  const files: File[] = []
  for (const item of Array.from(event.clipboardData?.items ?? [])) {
    if (item.kind !== 'file' || !item.type.startsWith('image/')) continue
    const file = item.getAsFile()
    if (file) files.push(file)
  }
  return files
}
