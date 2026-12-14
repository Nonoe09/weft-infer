// Conversation surface for the desktop agent: persisted transcript plus the live turn.
// Tool cards are rebuilt from the transcript, and revert is conflict-aware and idempotent.

import { useEffect, useRef, useState } from 'react'

import type { ToolView } from '../../api/desktop'
import { Button } from '../../components/controls'
import { Markdown } from '../../components/Markdown'
import { Modal } from '../../components/Modal'
import { useStore } from '../../stores/createStore'
import { regenerate, revertTurn, useAgent } from '../../stores/agent'
import { desktopStore } from '../../stores/desktop'
import { ToolTimeline } from '../agent/ToolTimeline'
import { RegenerateAction, RevertAction } from './ChatActions'
import { FirstRunCard } from './FirstRunCard'
import { MediaJobCard } from './MediaJobCard'
import { MessageAttachments } from './MediaArtifacts'
import { Reasoning } from './Reasoning'
import { toolsForMessage } from './toolHistory'
import { refreshJobs, useSessionJobs } from '../../stores/media'

export function DesktopChat() {
  const { messages, session, activeSessionId, turnStates } = useStore(desktopStore)
  const agent = useAgent()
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
    // The queue is persisted, so a session switch (or a restart) still shows its jobs.
    void refreshJobs(activeSessionId)
  }, [activeSessionId])

  useEffect(() => {
    if (!stick.current) return
    anchor.current?.scrollIntoView({ block: 'end' })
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
    if (report.already_reverted) {
      setNote('that turn is already reverted')
      return
    }
    if (report.restored.length === 0 && report.deleted.length === 0 && report.conflicts.length > 0) {
      setConflict({ turnId, files: report.conflicts })
      return
    }
    const parts = [`restored ${report.restored.length}`, `deleted ${report.deleted.length}`]
    if (report.failed.length > 0) parts.push(`failed ${report.failed.length}`)
    if (report.conflicts.length > 0) parts.push(`forced ${report.conflicts.length}`)
    setNote(`turn ${turnId.slice(-6)}: ${parts.join(' · ')}`)
  }

  if (visible.length === 0 && !liveVisible && !agent.error) {
    const { reachable } = desktopStore.get()
    return (
      <div className="scroll-y min-h-0 flex-1 p-6">
        {!reachable ? <FirstRunCard /> : null}
        <div className="mx-auto mt-10 max-w-[560px] text-center">
          <p className="text-[13px] text-[var(--text-secondary)]">Weft Agent</p>
          <p className="mt-1 text-[11px] leading-relaxed text-[var(--text-tertiary)]">
            {session?.workspace_root
              ? 'The agent starts by reading the project context, then edits surgically and verifies with real commands. Every write is snapshotted per turn.'
              : 'Ask anything: this session is pure chat. Bind a folder in the bar above when you want the agent to read, edit and run code.'}
          </p>
        </div>
      </div>
    )
  }

  return (
    <div ref={scroller} className="scroll-y min-h-0 flex-1 px-3 py-3 sm:px-5">
      <div className="mx-auto flex w-full max-w-[820px] flex-col gap-3">
        {visible.map((message) =>
          message.role === 'user' ? (
            <div key={message.id} className="flex flex-col items-end gap-1">
              <div className="max-w-[86%] rounded-[var(--radius-md)] border border-[var(--border-subtle)] bg-[var(--bg-elevated)] px-3 py-2 text-[13px] leading-relaxed whitespace-pre-wrap [overflow-wrap:anywhere] break-words">
                {message.content}
              </div>
              <MessageAttachments items={message.attachments ?? []} />
            </div>
          ) : (
            <div key={message.id} className="flex min-w-0 flex-col gap-1">
              {message.reasoning_content ? (
                <Reasoning text={message.reasoning_content} live={false} />
              ) : null}
              <ToolTimeline tools={toolMap.get(message.id) ?? []} />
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
          <div className="flex min-w-0 flex-col gap-1">
            {agent.reasoning ? <Reasoning text={agent.reasoning} live={agent.running} /> : null}
            <ToolTimeline tools={agent.tools} />
            {liveJobs.map((job) => (
              <MediaJobCard key={job.id} job={job} />
            ))}
            {agent.content ? <Markdown text={agent.content} /> : null}
            {agent.running && !agent.content ? (
              <p className="text-[12px] text-[var(--text-tertiary)]">
                {agent.tools.length > 0 ? 'working…' : 'thinking…'}
              </p>
            ) : null}
          </div>
        ) : null}

        {!agent.running && visible.length > 0 ? (
          <RegenerateAction busy={false} onClick={() => void regenerate()} />
        ) : null}

        {agent.error ? (
          <p className="rounded-[var(--radius-sm)] border border-[var(--error)] px-2 py-1 text-[11px] text-[var(--error-text)]">
            {agent.error}
          </p>
        ) : null}
        {note ? <p className="text-[10px] text-[var(--text-tertiary)]">{note}</p> : null}
        {agent.compressed ? (
          <p className="text-[10px] text-[var(--text-tertiary)]">context compacted to stay inside the window</p>
        ) : null}
        <div ref={anchor} />

        <Modal
          open={conflict !== null}
          title="Revert blocked by newer changes"
          onClose={() => setConflict(null)}
          width={520}
          footer={
            <>
              <Button variant="ghost" onClick={() => setConflict(null)}>
                Cancel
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
                Force revert
              </Button>
            </>
          }
        >
          <div className="space-y-2 text-[12px] text-[var(--text-secondary)]">
            <p>
              {forceable
                ? 'These files changed after this turn. Force-reverting will overwrite those newer edits with the snapshot.'
                : 'This turn was recorded in a different workspace. Bind the original folder (or start a new turn) instead; a force revert is not allowed across workspaces.'}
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
      </div>
    </div>
  )
}
