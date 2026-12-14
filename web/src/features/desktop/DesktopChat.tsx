// The Loom conversation: a centred thread, woven tool nodes, and conflict-safe revert.
import { useEffect, useRef, useState } from 'react'

import type { ToolView } from '../../api/desktop'
import { Button } from '../../components/controls'
import { Markdown } from '../../components/Markdown'
import { Modal } from '../../components/Modal'
import { useI18n } from '../../i18n'
import { useStore } from '../../stores/createStore'
import { regenerate, retryTurn, revertTurn, useAgent } from '../../stores/agent'
import { desktopStore } from '../../stores/desktop'
import { refreshJobs, useSessionJobs } from '../../stores/media'
import { TodoStrip } from '../agent/TodoStrip'
import { ToolTimeline } from '../agent/ToolTimeline'
import { RegenerateAction, RevertAction } from './ChatActions'
import { FirstRunCard } from './FirstRunCard'
import { MediaJobCard } from './MediaJobCard'
import { MessageAttachments } from './MediaArtifacts'
import { Reasoning } from './Reasoning'
import { toolsForMessage } from './toolHistory'
import { LoomZeroState } from '../loom/LoomZeroState'

export function DesktopChat() {
  const { messages, activeSessionId, turnStates } = useStore(desktopStore)
  const agent = useAgent()
  const { t } = useI18n()
  const jobs = useSessionJobs(activeSessionId)
  const liveJobs = jobs.filter((job) => job.status === 'queued' || job.status === 'running')
  const scroller = useRef<HTMLDivElement>(null)
  const anchor = useRef<HTMLDivElement>(null)
  const stick = useRef(true)
  const [note, setNote] = useState('')
  const [reverting, setReverting] = useState('')
  const [conflict, setConflict] = useState<{ turnId: string; files: string[] } | null>(null)

  useEffect(() => {
    const element = scroller.current
    if (!element) return
    const onScroll = (): void => {
      stick.current = element.scrollHeight - element.scrollTop - element.clientHeight < 80
    }
    element.addEventListener('scroll', onScroll, { passive: true })
    return () => element.removeEventListener('scroll', onScroll)
  }, [])

  useEffect(() => {
    stick.current = true
    anchor.current?.scrollIntoView({ block: 'end' })
    void refreshJobs(activeSessionId)
  }, [activeSessionId])

  useEffect(() => {
    if (stick.current) anchor.current?.scrollIntoView({ block: 'end' })
  }, [messages.length, agent.content.length, agent.tools.length, jobs.length])

  const toolMap = new Map<string, ToolView[]>()
  messages.forEach((message, index) => {
    if (message.role === 'assistant' && message.tool_calls.length > 0) {
      toolMap.set(message.id, toolsForMessage(messages, index))
    }
  })
  const visible = messages.filter((m) => m.role === 'user' || m.role === 'assistant')
  const liveVisible = agent.running || agent.content.length > 0 || agent.tools.length > 0
  const forceable = !(conflict?.files ?? []).some((file) => file.includes('different workspace'))

  const revert = async (turnId: string, force = false): Promise<void> => {
    setReverting(turnId)
    const report = await revertTurn(turnId, force)
    setReverting('')
    if (!report) return
    if (report.already_reverted) return setNote(t('That turn is already reverted.'))
    if (report.restored.length === 0 && report.deleted.length === 0 && report.conflicts.length > 0) {
      setConflict({ turnId, files: report.conflicts })
      return
    }
    const parts = [
      t('restored {n}', { n: report.restored.length }),
      t('deleted {n}', { n: report.deleted.length }),
    ]
    if (report.failed.length > 0) parts.push(t('failed {n}', { n: report.failed.length }))
    if (report.conflicts.length > 0) parts.push(t('forced {n}', { n: report.conflicts.length }))
    setNote(`${t('Turn')} ${turnId.slice(-6)} · ${parts.join(' · ')}`)
  }

  if (visible.length === 0 && !liveVisible && !agent.error) {
    const { reachable } = desktopStore.get()
    return (
      <div className="loom-thread-scroll">
        <div className="loom-thread-wrap">
          {!reachable ? <FirstRunCard /> : null}
          <LoomZeroState />
        </div>
      </div>
    )
  }

  return (
    <div ref={scroller} className="loom-thread-scroll">
      <div className="loom-thread-wrap flex flex-col gap-5">
        <TodoStrip todos={agent.todos} />

        {visible.map((message) =>
          message.role === 'user' ? (
            <div key={message.id} className="flex flex-col items-end gap-1.5">
              <div className="loom-user">{message.content}</div>
              <MessageAttachments items={message.attachments ?? []} />
            </div>
          ) : (
            <div key={message.id} className="loom-assistant">
              {message.reasoning_content || (toolMap.get(message.id) ?? []).length > 0 ? (
                <div className="loom-thread">
                  {message.reasoning_content ? (
                    <div className="loom-node">
                      <Reasoning text={message.reasoning_content} live={false} />
                    </div>
                  ) : null}
                  <ToolTimeline tools={toolMap.get(message.id) ?? []} />
                </div>
              ) : null}
              {message.content ? <Markdown text={message.content} /> : null}
              <MessageAttachments items={message.attachments ?? []} />
              {message.turn_id && turnStates[message.turn_id] && !agent.running ? (
                <RevertAction
                  turnId={message.turn_id}
                  reverted={turnStates[message.turn_id]?.reverted ?? false}
                  busy={reverting === message.turn_id}
                  onClick={() => void revert(message.turn_id)}
                />
              ) : null}
            </div>
          ),
        )}

        {liveVisible ? (
          <div className="loom-assistant">
            {agent.reasoning || agent.tools.length > 0 || liveJobs.length > 0 ? (
              <div className="loom-thread">
                {agent.reasoning ? (
                  <div className="loom-node" data-live={agent.running}>
                    <Reasoning text={agent.reasoning} live={agent.running} />
                  </div>
                ) : null}
                <ToolTimeline tools={agent.tools} />
                {liveJobs.map((job) => (
                  <div key={job.id} className="loom-node" data-live="true">
                    <MediaJobCard job={job} />
                  </div>
                ))}
              </div>
            ) : null}
            {agent.content ? <Markdown text={agent.content} /> : null}
            {agent.running && !agent.content ? (
              <p className="text-[12px] text-[var(--text-tertiary)]">
                {agent.tools.length > 0 ? t('Working…') : t('Thinking…')}
              </p>
            ) : null}
          </div>
        ) : null}

        {!agent.running && visible.length > 0 ? (
          <RegenerateAction busy={false} onClick={() => void regenerate()} />
        ) : null}
        {agent.error ? (
          <div className="flex flex-wrap items-center justify-between gap-2 rounded-[var(--radius-sm)] border border-[var(--border-subtle)] bg-[var(--badge-error-bg)] px-3 py-2 text-[11px] text-[var(--error-text)]">
            <span className="min-w-0 break-words">{agent.error}</span>
            <Button variant="ghost" onClick={() => void retryTurn()}>
              {t('retry')}
            </Button>
          </div>
        ) : null}
        {note ? <p className="text-[10px] text-[var(--text-tertiary)]">{note}</p> : null}
        {agent.compressed ? <p className="text-[10px] text-[var(--text-tertiary)]">{t('Context compacted to stay inside the window.')}</p> : null}
        <div ref={anchor} />
      </div>

      <Modal
        open={conflict !== null}
        title={t('Revert blocked by newer changes')}
        onClose={() => setConflict(null)}
        width={520}
        footer={
          <>
            <Button variant="ghost" onClick={() => setConflict(null)}>
              {t('Cancel')}
            </Button>
            <Button
              variant="danger"
              disabled={!forceable}
              onClick={() => {
                const pending = conflict
                setConflict(null)
                if (pending) void revert(pending.turnId, true)
              }}
            >
              {t('Force revert')}
            </Button>
          </>
        }
      >
        <div className="space-y-3 text-[12px] text-[var(--text-secondary)]">
          <p>{forceable ? t('These files changed after this turn. Force-reverting overwrites newer edits with the snapshot.') : t('This turn was recorded in a different workspace. Bind the original folder or start a new turn.')}</p>
          <ul className="scroll-y max-h-[200px] space-y-0.5 font-mono text-[11px]">
            {(conflict?.files ?? []).map((file) => (
              <li key={file} className="break-all">
                {file}
              </li>
            ))}
          </ul>
        </div>
      </Modal>
    </div>
  )
}
