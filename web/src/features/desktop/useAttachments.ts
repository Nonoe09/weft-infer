// Attachment intake for the composer: picker, paste and drag & drop all funnel here.
//
// Validation happens twice on purpose. The browser side keeps a mistake cheap (a 40 MB
// drop never crosses IPC), and Rust still re-checks the magic number, the size and the
// path, because the webview cannot be trusted with a filesystem.

import { useCallback, useState, type ClipboardEvent } from 'react'

import { desktop, type Attachment } from '../../api/desktop'
import { caps } from '../../stores/desktop'

export const MAX_IMAGES = 4
const MAX_BYTES = 20 * 1024 * 1024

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

async function toPngIfNeeded(file: File): Promise<{ data: string; name: string }> {
  const isWebp = file.type === 'image/webp' || /\.webp$/i.test(file.name)
  if (!isWebp) return { data: await readAsDataUrl(file), name: file.name }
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
    return { data: canvas.toDataURL('image/png'), name: file.name.replace(/\.webp$/i, '.png') }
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
  const canAttach = caps.localMedia && Boolean(sessionId)

  const add = useCallback(
    async (files: File[]) => {
      if (!sessionId) return
      const images = files.filter((file) => file.type.startsWith('image/'))
      if (images.length === 0) {
        setError('only images can be attached')
        return
      }
      const room = MAX_IMAGES - items.length
      if (room <= 0) {
        setError(`up to ${MAX_IMAGES} images per message`)
        return
      }
      setBusy(true)
      setError('')
      const accepted: Attachment[] = []
      for (const file of images.slice(0, room)) {
        if (file.size > MAX_BYTES) {
          setError(`${file.name} is larger than 20 MB`)
          continue
        }
        try {
          const converted = await toPngIfNeeded(file)
          accepted.push(
            await desktop.attachments.save(sessionId, converted.data, undefined, converted.name),
          )
        } catch (err) {
          setError(describe(err))
        }
      }
      if (accepted.length > 0) setItems((current) => [...current, ...accepted])
      if (images.length > room) setError(`up to ${MAX_IMAGES} images per message`)
      setBusy(false)
    },
    [items.length, sessionId],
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

/** True when a clipboard payload contains at least one image. */
export function clipboardImages(event: ClipboardEvent): File[] {
  const files: File[] = []
  for (const item of Array.from(event.clipboardData?.items ?? [])) {
    if (item.kind !== 'file' || !item.type.startsWith('image/')) continue
    const file = item.getAsFile()
    if (file) files.push(file)
  }
  return files
}
