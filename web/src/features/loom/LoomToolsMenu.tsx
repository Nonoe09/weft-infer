// A single "Tools & extensions" shelf for the dock: active tools plus every panel that
// used to live in the old workspace toolbar.
import { BookOpen, FileStack, ImagePlus, SlidersHorizontal, Wrench } from 'lucide-react'
import { useEffect, useRef, useState } from 'react'

import { desktop, type PermissionMode } from '../../api/desktop'
import { FixedPopover } from '../../components/FixedPopover'
import { Modal } from '../../components/Modal'
import { useI18n } from '../../i18n'
import { useStore } from '../../stores/createStore'
import { caps, desktopStore } from '../../stores/desktop'
import { McpDialog } from '../desktop/McpDialog'
import { MediaDialog } from '../desktop/MediaDialog'
import { SessionParamsDialog } from '../desktop/SessionParamsDialog'
import { SkillsDialog } from './SkillsDialog'

export function LoomToolsMenu({ mode }: { mode: PermissionMode }) {
  const { session } = useStore(desktopStore)
  const { t } = useI18n()
  const [open, setOpen] = useState(false)
  const trigger = useRef<HTMLButtonElement>(null)
  const [toolsOpen, setToolsOpen] = useState(false)
  const [mcpOpen, setMcpOpen] = useState(false)
  const [mediaOpen, setMediaOpen] = useState(false)
  const [paramsOpen, setParamsOpen] = useState(false)
  const [skillsOpen, setSkillsOpen] = useState(false)
  const [tools, setTools] = useState<string[]>([])

  useEffect(() => {
    let moved = false
    if (!session) {
      setTools([])
      return
    }
    void desktop.tools(mode).then(
      (names) => {
        if (!moved) setTools(names)
      },
      () => {
        if (!moved) setTools([])
      },
    )
    return () => {
      moved = true
    }
  }, [session, mode])

  const choose = (action: () => void): void => {
    setOpen(false)
    action()
  }

  return (
    <div className="relative">
      <button
        ref={trigger}
        type="button"
        className="loom-dock-tool"
        aria-expanded={open}
        aria-label={t('Tools')}
        title={tools.length > 0 ? tools.join('\n') : t('No tools: this session is pure chat.')}
        onClick={() => setOpen((value) => !value)}
      >
        <Wrench size={12} strokeWidth={1.7} />
        <span className="loom-tooltext">{t('{n} tools', { n: tools.length })}</span>
      </button>

      <FixedPopover
        open={open}
        anchor={trigger}
        onClose={() => setOpen(false)}
        width={280}
        align="left"
        prefer="top"
        label={t('Tools')}
        className="loom-tools-pop p-1.5"
      >
          <button
            type="button"
            onClick={() => choose(() => setToolsOpen(true))}
            title={tools.length > 0 ? tools.join('\n') : t('No tools: this session is pure chat.')}
          >
            <FileStack size={13} />
            <span className="flex-1">{t('{n} tools', { n: tools.length })}</span>
          </button>
          <button type="button" onClick={() => choose(() => setMcpOpen(true))}>
            <Wrench size={13} />
            <span className="flex-1">{t('MCP servers')}</span>
          </button>
          <button type="button" onClick={() => choose(() => setSkillsOpen(true))}>
            <BookOpen size={13} />
            <span className="flex-1">{t('Skills')}</span>
          </button>
          {caps.localMedia ? (
            <button type="button" onClick={() => choose(() => setMediaOpen(true))}>
              <ImagePlus size={13} />
              <span className="flex-1">{t('Media providers')}</span>
            </button>
          ) : null}
          <button type="button" onClick={() => choose(() => setParamsOpen(true))}>
            <SlidersHorizontal size={13} />
            <span className="flex-1">{t('Session parameters')}</span>
          </button>
      </FixedPopover>

      <Modal open={toolsOpen} title={t('Tools')} onClose={() => setToolsOpen(false)} width={420}>
        {tools.length === 0 ? (
          <p className="text-[11px] text-[var(--text-tertiary)]">{t('No tools: this session is pure chat.')}</p>
        ) : (
          <ul className="space-y-1 font-mono text-[11px] text-[var(--text-secondary)]">
            {tools.map((name) => (
              <li key={name} className="break-all">
                {name}
              </li>
            ))}
          </ul>
        )}
      </Modal>

      <SessionParamsDialog open={paramsOpen} onClose={() => setParamsOpen(false)} />
      <McpDialog open={mcpOpen} onClose={() => setMcpOpen(false)} />
      <MediaDialog open={mediaOpen} onClose={() => setMediaOpen(false)} />
      <SkillsDialog open={skillsOpen} onClose={() => setSkillsOpen(false)} />
    </div>
  )
}
