// The Loom Dock: a floating composer with one context shelf, one tool row and one send action.
import { Brain, FolderOpen, Paperclip, Send, Square } from 'lucide-react'
import { useEffect, useRef, useState, type ClipboardEvent, type DragEvent } from 'react'
import type { PermissionMode, ThinkingMode } from '../../api/desktop'
import { useI18n } from '../../i18n'
import { useStore } from '../../stores/createStore'
import { abortTurn, sendPrompt, useAgent } from '../../stores/agent'
import { desktopStore, updateActiveSession, setPermission, bindWorkspace, unbindWorkspace } from '../../stores/desktop'
import { useSessionJobs } from '../../stores/media'
import { ATTACH_ACCEPT, clipboardImages, MAX_ATTACHMENTS, useAttachments } from '../desktop/useAttachments'
import { LoomDockContext } from './LoomDockContext'
import { LoomToolsMenu } from './LoomToolsMenu'
import { SkillSlashMenu } from './SkillSlashMenu'
import { useSlashSkills } from './useSlashSkills'
const MODES: Array<{ id: PermissionMode; key: 'Plan' | 'Ask' | 'Auto' }> = [
  { id: 'plan', key: 'Plan' },
  { id: 'ask', key: 'Ask' },
  { id: 'auto_edit', key: 'Auto' },
]
const THINK_LABEL: Record<ThinkingMode, 'Auto' | 'Think' | 'Direct'> = { auto: 'Auto', on: 'Think', off: 'Direct' }
const THINK_ORDER: ThinkingMode[] = ['auto', 'on', 'off']
export function LoomDock() {
  const { session, workspace, activeSessionId } = useStore(desktopStore)
  const { running } = useAgent()
  const { t } = useI18n()
  const [text, setText] = useState('')
  const [dragging, setDragging] = useState(false)
  const sending = useRef(false)
  const picker = useRef<HTMLInputElement>(null)
  const field = useRef<HTMLTextAreaElement>(null)
  const attachments = useAttachments(session?.id)
  const jobs = useSessionJobs(activeSessionId)
  const live = jobs.filter((job) => job.status === 'queued' || job.status === 'running')
  const progress = live.length > 0 ? Math.max(3, ...live.map((job) => job.progress)) : 0
  const ready = Boolean(session)
  const bound = Boolean(session?.workspace_root)
  const mode = session?.permission_mode ?? 'ask'
  const think = session?.thinking_mode ?? 'auto'
  const sendable = text.trim().length > 0 || attachments.items.length > 0
  const pickSkill = (name: string): void => {
    setText(`/${name} `)
    window.requestAnimationFrame(() => field.current?.focus())
  }
  const slash = useSlashSkills(text, session?.workspace_root ?? '', pickSkill)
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
    if (!ready || running || !sendable || attachments.busy || sending.current) return
    sending.current = true
    const value = text.trim() || t('Please analyze these files.')
    const picked = attachments.items
    setText('')
    attachments.clear()
    void sendPrompt(value, picked).finally(() => {
      sending.current = false
    })
  }
  const choose = (next: PermissionMode): void => {
    if (!bound) {
      void bindWorkspace()
      return
    }
    void setPermission(next)
  }
  const cycleThink = (): void => {
    const next = THINK_ORDER[(THINK_ORDER.indexOf(think) + 1) % THINK_ORDER.length]!
    void updateActiveSession({ thinking_mode: next })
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
    ? t('Message, or drop images, PDFs and documents…')
    : running
      ? t('Agent is working… (Stop to abort)')
      : t('Message, or drop images, PDFs and documents…')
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
            <span className="flex-none">{t('{n} generation in progress', { n: live.length })}</span>
            <span className="loom-bar"><span style={{ width: `${progress}%` }} /></span>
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
              if (slash.handleKey(event)) return
              if (event.key === 'Enter' && !event.shiftKey) {
                event.preventDefault()
                submit()
              }
            }}
          />
        </div>
        <div className="loom-dock-tools">
          <div className="loom-seg" role="group" aria-label={t('Permission mode')}>
            {MODES.map((entry) => (
              <button
                key={entry.id}
                type="button"
                aria-pressed={bound && mode === entry.id}
                aria-disabled={!bound}
                title={bound ? undefined : t('Bind a folder first: tools stay off in pure chat.')}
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
            aria-label={t('Thinking mode')}
            title={`${t('Thinking mode')} · ${t(THINK_LABEL[think])}`}
            onClick={cycleThink}
          >
            <Brain size={12} strokeWidth={1.7} />
            <span className="loom-tooltext">{t(THINK_LABEL[think])}</span>
          </button>
          {!bound ? (
            <button
              type="button"
              className="loom-dock-tool"
              aria-label={t('Bind workspace')}
              title={t('Bind workspace')}
              onClick={() => void bindWorkspace()}
            >
              <FolderOpen size={12} strokeWidth={1.7} />
              <span className="loom-tooltext">{t('Bind workspace')}</span>
            </button>
          ) : null}
          <button
            type="button"
            className="loom-dock-tool"
            onClick={() => picker.current?.click()}
            disabled={!ready || attachments.busy || attachments.items.length >= MAX_ATTACHMENTS}
            aria-label={t('Attach files')}
            title={t('Attach images, PDFs or text/code documents (or paste / drop)')}
          >
            <Paperclip size={12} strokeWidth={1.7} />
            <span className="loom-tooltext">{t('Attach files')}</span>
          </button>
          <input
            ref={picker}
            type="file"
            accept={ATTACH_ACCEPT}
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
          {running ? (
            <button type="button" className="loom-send stop" onClick={() => void abortTurn()} aria-label={t('Stop')}>
              <Square size={12} strokeWidth={2.2} />
              <span className="hidden sm:inline">{t('Stop')}</span>
            </button>
          ) : (
            <button
              type="button"
              className="loom-send"
              onClick={submit}
              disabled={!ready || !sendable || attachments.busy}
              aria-label={t('Send')}
              title={bound ? t('Send') : t('Message, or drop images, PDFs and documents…')}
            >
              <Send size={12} strokeWidth={2.1} />
              <span className="hidden sm:inline">{t('Send')}</span>
            </button>
          )}
        </div>
      </div>
      <SkillSlashMenu
        open={slash.open}
        anchor={field}
        items={slash.items}
        active={slash.active}
        onHover={slash.setActive}
        onPick={pickSkill}
        onClose={slash.close}
      />
    </div>
  )
}
