// The Loom Dock: every action now lives in one floating, focused surface.
import { FolderOpen, ImagePlus, Send, Square } from 'lucide-react'
import { useEffect, useRef, useState, type ClipboardEvent, type DragEvent } from 'react'

import type { PermissionMode } from '../../api/desktop'
import { useI18n } from '../../i18n'
import { useStore } from '../../stores/createStore'
import { abortTurn, sendPrompt, useAgent } from '../../stores/agent'
import { desktopStore, setPermission, bindWorkspace, unbindWorkspace } from '../../stores/desktop'
import { useSessionJobs } from '../../stores/media'
import { clipboardImages, MAX_IMAGES, useAttachments } from '../desktop/useAttachments'
import { LoomDockContext } from './LoomDockContext'
import { LoomToolsMenu } from './LoomToolsMenu'

const MODES: Array<{ id: PermissionMode; key: 'dock.mode.plan' | 'dock.mode.ask' | 'dock.mode.auto' }> = [
  { id: 'plan', key: 'dock.mode.plan' },
  { id: 'ask', key: 'dock.mode.ask' },
  { id: 'auto_edit', key: 'dock.mode.auto' },
]

function folderName(root: string): string {
  const parts = root.split(/[\\/]/).filter(Boolean)
  return parts[parts.length - 1] ?? root
}

export function LoomDock() {
  const { session, workspace, activeSessionId } = useStore(desktopStore)
  const { running } = useAgent()
  const { t } = useI18n()
  const [text, setText] = useState('')
  const [dragging, setDragging] = useState(false)
  const picker = useRef<HTMLInputElement>(null)
  const field = useRef<HTMLTextAreaElement>(null)
  const attachments = useAttachments(session?.id)
  const jobs = useSessionJobs(activeSessionId)
  const live = jobs.filter((job) => job.status === 'queued' || job.status === 'running')
  const progress = live.length > 0 ? Math.max(3, ...live.map((job) => job.progress)) : 0
  const ready = Boolean(session)
  const bound = Boolean(session?.workspace_root)
  const mode = session?.permission_mode ?? 'ask'
  const sendable = text.trim().length > 0 || attachments.items.length > 0

  useEffect(() => {
    const fill = (event: Event): void => {
      const value = (event as CustomEvent<string>).detail
      if (!value) return
      setText(value)
      window.requestAnimationFrame(() => field.current?.focus())
    }
    window.addEventListener('weft:compose', fill)
    return () => window.removeEventListener('weft:compose', fill)
  }, [])

  useEffect(() => {
    const node = field.current
    if (!node) return
    node.style.height = 'auto'
    node.style.height = `${Math.min(180, node.scrollHeight)}px`
  }, [text])

  useEffect(() => {
    const pick = (): void => picker.current?.click()
    window.addEventListener('weft:pick-image', pick)
    return () => window.removeEventListener('weft:pick-image', pick)
  }, [])

  const submit = (): void => {
    if (!ready || running || !sendable) return
    const value = text.trim() || 'Describe this image.'
    const picked = attachments.items
    setText('')
    attachments.clear()
    void sendPrompt(value, picked)
  }

  const choose = (next: PermissionMode): void => {
    if (!bound) {
      void bindWorkspace()
      return
    }
    void setPermission(next)
  }

  const onPaste = (event: ClipboardEvent<HTMLTextAreaElement>): void => {
    if (!attachments.canAttach) return
    const files = clipboardImages(event)
    if (files.length === 0) return
    event.preventDefault()
    void attachments.add(files)
  }

  const onDrop = (event: DragEvent<HTMLDivElement>): void => {
    event.preventDefault()
    setDragging(false)
    if (attachments.canAttach) {
      const files = Array.from(event.dataTransfer.files)
      if (files.length > 0) void attachments.add(files)
    }
  }

  const placeholder = !ready
    ? t('dock.placeholderChat')
    : running
      ? t('dock.placeholderRunning')
      : bound
        ? t('dock.placeholderBound')
        : t('dock.placeholderChat')

  return (
    <div className="loom-dockwrap">
      <div
        className={`loom-dock ${dragging ? 'dragging' : ''}`}
        onDragOver={(event) => {
          if (!attachments.canAttach) return
          event.preventDefault()
          setDragging(true)
        }}
        onDragLeave={() => setDragging(false)}
        onDrop={onDrop}
      >
        {live.length > 0 ? (
          <div className="loom-dock-live">
            <span className="loom-dot warn pulse-dot" />
            <span className="flex-none">{t('dock.generating', { n: live.length })}</span>
            <span className="loom-bar">
              <span style={{ width: `${progress}%` }} />
            </span>
            <span className="tnum flex-none">{Math.round(progress)}%</span>
          </div>
        ) : null}

        <LoomDockContext
          session={session}
          attachments={attachments}
          entries={workspace?.entries ?? 0}
          onUnbind={() => void unbindWorkspace()}
        />

        <div className="loom-dock-input">
          <textarea
            ref={field}
            rows={1}
            value={text}
            aria-label="Message the agent"
            placeholder={placeholder}
            disabled={!ready}
            onChange={(event) => setText(event.target.value)}
            onPaste={onPaste}
            onKeyDown={(event) => {
              if (event.nativeEvent.isComposing || event.keyCode === 229) return
              if (event.key === 'Enter' && !event.shiftKey) {
                event.preventDefault()
                submit()
              }
            }}
          />
          {running ? (
            <button type="button" className="loom-send stop" onClick={() => void abortTurn()} aria-label={t('dock.stop')}>
              <Square size={12} strokeWidth={2.2} />
              <span className="hidden sm:inline">{t('dock.stop')}</span>
            </button>
          ) : (
            <button
              type="button"
              className="loom-send"
              onClick={submit}
              disabled={!ready || !sendable}
              aria-label={t('dock.send')}
              title={bound ? t('dock.send') : t('dock.placeholderChat')}
            >
              <Send size={12} strokeWidth={2.1} />
              <span className="hidden sm:inline">{t('dock.send')}</span>
            </button>
          )}
        </div>

        <div className="loom-dock-tools">
          <div className="loom-seg" role="group" aria-label={t('dock.permissions')}>
            {MODES.map((entry) => (
              <button
                key={entry.id}
                type="button"
                aria-pressed={bound && mode === entry.id}
                aria-disabled={!bound}
                title={bound ? undefined : t('dock.bindFirst')}
                onClick={() => choose(entry.id)}
                className={bound ? '' : 'opacity-60'}
              >
                {t(entry.key)}
              </button>
            ))}
          </div>

          <button
            type="button"
            className="loom-dock-tool"
            aria-label={t('dock.bind')}
            title={bound ? session?.workspace_root ?? t('dock.bind') : t('dock.bind')}
            onClick={() => void bindWorkspace()}
          >
            <FolderOpen size={12} strokeWidth={1.7} />
            <span className="loom-tooltext max-w-[120px] truncate">
              {bound ? folderName(session?.workspace_root ?? '') : t('dock.bind')}
            </span>
          </button>

          <button
            type="button"
            className="loom-dock-tool"
            onClick={() => picker.current?.click()}
            disabled={!ready || attachments.busy || attachments.items.length >= MAX_IMAGES}
            aria-label={t('dock.attach')}
            title={t('dock.attachHint')}
          >
            <ImagePlus size={12} strokeWidth={1.7} />
            <span className="loom-tooltext">{t('dock.attach')}</span>
          </button>
          <input
            ref={picker}
            type="file"
            accept="image/png,image/jpeg,image/webp,image/gif"
            multiple
            hidden
            onChange={(event) => {
              const files = Array.from(event.target.files ?? [])
              event.target.value = ''
              if (files.length > 0) void attachments.add(files)
            }}
          />

          <LoomToolsMenu mode={mode} bound={bound} />
          <span className="flex-1" />
          <span className="hidden truncate text-[9px] text-[var(--text-tertiary)] sm:block">
            {t('empty.hint')}
          </span>
        </div>
      </div>
    </div>
  )
}
