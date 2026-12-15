// The Loom conversation: a centred thread, woven tool nodes, smart follow-scroll and
// conflict-safe revert.
import { useEffect, useState } from 'react'

import type { ToolView } from '../../api/desktop'
import { BackToBottom } from '../../components/BackToBottom'
import { Button } from '../../components/controls'
import { Markdown } from '../../components/Markdown'
import { Modal } from '../../components/Modal'
import { useI18n } from '../../i18n'
import { useAutoScroll } from '../../lib/useAutoScroll'
import { useStore } from '../../stores/createStore'
import {
  deleteMessage,
  editAndResendMessage,
  regenerate,
  retryTurn,
  revertTurn,
  useAgent,
} from '../../stores/agent'
import { desktopStore } from '../../stores/desktop'
import { refreshJobs, useSessionJobs } from '../../stores/media'
import { TodoStrip } from '../agent/TodoStrip'
import { ToolTimeline } from '../agent/ToolTimeline'
import { FirstRunCard } from './FirstRunCard'
import { MediaJobCard } from './MediaJobCard'
import { MessageRow } from './MessageRow'
import { Reasoning } from './Reasoning'
import { toolsForMessage } from './toolHistory'
import { LoomZeroState } from '../loom/LoomZeroState'

export function DesktopChat() {
  const { messages, activeSessionId, turnStates } = useStore(desktopStore)
  const agent = useAgent()
  const { t } = useI18n()
  const jobs = useSessionJobs(activeSessionId)
  const liveJobs = jobs.filter((job) => job.status === 'queued' || job.status === 'running')
  const revision = `${messages.length}:${agent.content.length}:${agent.reasoning.length}:${agent.tools.length}:${jobs.length}`
  const { scrollerRef, contentRef, showJump, scrollToBottom, resetToBottom } =
    useAutoScroll<HTMLDivElement>(activeSessionId, revision)
  const [note, setNote] = useState('')
  const [reverting, setReverting] = useState('')
  const [conflict, setConflict] = useState<{ turnId: string; files: string[] } | null>(null)

  useEffect(() => {
    void refreshJobs(activeSessionId)
  }, [activeSessionId])

  const toolMap = new Map<string, ToolView[]>()
  messages.forEach((message, index) => {
    if (message.role === 'assistant' && message.tool_calls.length > 0) {
      toolMap.set(message.id, toolsForMessage(messages, index))
    }
  })
  const visible = messages.filter((m) => m.role === 'user' || m.role === 'assistant')
  const lastUser = [...visible].reverse().find((m) => m.role === 'user')
  const lastUserId = lastUser?.id ?? ''
  const lastAssistant = [...visible].reverse().find((m) => m.role === 'assistant')
  const liveVisible = agent.running || agent.content.length > 0 || agent.tools.length > 0 || liveJobs.length > 0
  const forceable = !(conflict?.files ?? []).some((file) => file.includes('different workspace'))

  // A newly sent user message always re-pins and jumps to the fresh turn.
  useEffect(() => {
    if (lastUserId) resetToBottom()
  }, [lastUserId, resetToBottom])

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

  return (
    <>
      <div ref={scrollerRef} className="loom-thread-scroll">
        <div ref={contentRef} className="loom-thread-wrap flex flex-col gap-5">
          {visible.length === 0 && !liveVisible && !agent.error ? (
            <>
              {!desktopStore.get().reachable ? <FirstRunCard /> : null}
              <LoomZeroState />
            </>
          ) : null}
          <TodoStrip todos={agent.todos} />

          {visible.map((message) => (
            <MessageRow
              key={message.id}
              message={message}
              tools={toolMap.get(message.id) ?? []}
              turnState={message.turn_id ? turnStates[message.turn_id] : undefined}
              reverting={Boolean(message.turn_id) && reverting === message.turn_id}
              busy={agent.running}
              canRegenerate={message.id === lastAssistant?.id && !agent.running}
              onRegenerate={() => void regenerate()}
              onRevert={() => {
                if (message.turn_id) void revert(message.turn_id)
              }}
              onEditResend={(row, text) => void editAndResendMessage(row.id, text, row.attachments ?? [])}
              onDelete={(row) => void deleteMessage(row.id)}
            />
          ))}

          {liveVisible ? (
            <div className="loom-assistant">
              {agent.reasoning || agent.tools.length > 0 || liveJobs.length > 0 ? (
                <div className="loom-thread">
                  {agent.reasoning ? (
                    <div className="loom-node" data-live={agent.running && agent.content.length === 0}>
                      <Reasoning
                        text={agent.reasoning}
                        live={agent.running && agent.content.length === 0}
                        turnId={agent.turnId}
                      />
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
              {agent.content ? <Markdown text={agent.content} streaming={agent.running} /> : null}
              {agent.running && !agent.content ? (
                <p className="text-[12px] text-[var(--text-tertiary)]">
                  {agent.status === 'aborting'
                    ? t('Stopping…')
                    : agent.tools.length > 0
                      ? t('Working…')
                      : t('Thinking…')}
                </p>
              ) : null}
            </div>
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
          {agent.compressed ? (
            <p className="text-[10px] text-[var(--text-tertiary)]">
              {t('Context compacted to stay inside the window.')}
            </p>
          ) : null}
        </div>
      </div>
      <BackToBottom
        visible={showJump}
        active={agent.running}
        onClick={() => scrollToBottom(true)}
      />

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
          <p>
            {forceable
              ? t('These files changed after this turn. Force-reverting overwrites newer edits with the snapshot.')
              : t('This turn was recorded in a different workspace. Bind the original folder or start a new turn.')}
          </p>
          <ul className="scroll-y max-h-[200px] space-y-0.5 font-mono text-[11px]">
            {(conflict?.files ?? []).map((file) => (
              <li key={file} className="break-all">
                {file}
              </li>
            ))}
          </ul>
        </div>
      </Modal>
    </>
  )
}
