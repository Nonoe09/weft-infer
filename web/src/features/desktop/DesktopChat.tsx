// Conversation surface for the desktop agent: persisted transcript plus the live turn
// (streamed reasoning/content, tool timeline, todo strip lives above it).

import { ChevronRight, RotateCcw } from 'lucide-react'
import { useEffect, useRef, useState } from 'react'

import { Markdown } from '../../components/Markdown'
import { useStore } from '../../stores/createStore'
import { agentStore, revertTurn } from '../../stores/agent'
import { desktopStore } from '../../stores/desktop'
import { ToolTimeline } from '../agent/ToolTimeline'

function Reasoning({ text, live }: { text: string; live: boolean }) {
  const [open, setOpen] = useState(live)
  useEffect(() => {
    if (!live) setOpen(false)
  }, [live])
  return (
    <div className="mb-2 rounded-[var(--radius-sm)] border border-[var(--border-subtle)] bg-[var(--bg-elevated)]">
      <button
        type="button"
        onClick={() => setOpen((value) => !value)}
        aria-expanded={open}
        className="flex h-7 w-full items-center gap-1.5 px-2 text-[11px] text-[var(--text-secondary)]"
      >
        <ChevronRight
          size={12}
          strokeWidth={1.5}
          className="transition-transform"
          style={{ transform: open ? 'rotate(90deg)' : 'none' }}
        />
        reasoning
        {live ? <span className="pulse-dot ml-1 h-1 w-1 rounded-full bg-[var(--chart-1)]" /> : null}
      </button>
      {open ? (
        <pre className="scroll-y max-h-[220px] whitespace-pre-wrap border-t border-[var(--border-subtle)] px-2 py-1.5 font-mono text-[11px] leading-relaxed break-words text-[var(--text-secondary)]">
          {text}
        </pre>
      ) : null}
    </div>
  )
}

export function DesktopChat() {
  const { messages, session, activeSessionId } = useStore(desktopStore)
  const agent = useStore(agentStore)
  const anchor = useRef<HTMLDivElement>(null)
  const [note, setNote] = useState('')
  const [reverting, setReverting] = useState('')

  useEffect(() => {
    anchor.current?.scrollIntoView({ block: 'end' })
  }, [messages.length, agent.content.length, agent.tools.length, activeSessionId])

  const visible = messages.filter((m) => m.role === 'user' || m.role === 'assistant')
  const liveVisible = agent.running || agent.content.length > 0 || agent.tools.length > 0

  const revert = async (turnId: string): Promise<void> => {
    setReverting(turnId)
    const summary = await revertTurn(turnId)
    setReverting('')
    setNote(summary ? `turn ${turnId.slice(-6)}: ${summary}` : 'revert failed')
  }

  if (visible.length === 0 && !liveVisible) {
    return (
      <div className="scroll-y min-h-0 flex-1 p-6">
        <div className="mx-auto mt-10 max-w-[560px] text-center">
          <p className="text-[13px] text-[var(--text-secondary)]">Weft Agent</p>
          <p className="mt-1 text-[11px] leading-relaxed text-[var(--text-tertiary)]">
            {session?.workspace_root
              ? 'The agent starts by reading the project context, then edits surgically and verifies with real commands. Every write is snapshotted per turn.'
              : 'Bind a workspace folder in the bar above. The agent can only read and write inside it.'}
          </p>
        </div>
      </div>
    )
  }

  return (
    <div className="scroll-y min-h-0 flex-1 px-3 py-3 sm:px-5">
      <div className="mx-auto flex w-full max-w-[820px] flex-col gap-3">
        {visible.map((message) =>
          message.role === 'user' ? (
            <div key={message.id} className="flex justify-end">
              <div className="max-w-[86%] rounded-[var(--radius-md)] border border-[var(--border-subtle)] bg-[var(--bg-elevated)] px-3 py-2 text-[13px] leading-relaxed whitespace-pre-wrap [overflow-wrap:anywhere] break-words">
                {message.content}
              </div>
            </div>
          ) : (
            <div key={message.id} className="flex min-w-0 flex-col gap-1">
              {message.reasoning_content ? <Reasoning text={message.reasoning_content} live={false} /> : null}
              {message.content ? <Markdown text={message.content} /> : null}
              {!message.content && message.tool_calls.length > 0 ? (
                <p className="text-[11px] text-[var(--text-tertiary)]">
                  {message.tool_calls.length} tool call{message.tool_calls.length === 1 ? '' : 's'}
                </p>
              ) : null}
              {message.turn_id && !agent.running ? (
                <button
                  type="button"
                  onClick={() => void revert(message.turn_id)}
                  disabled={reverting === message.turn_id}
                  className="inline-flex w-fit items-center gap-1 text-[10px] text-[var(--text-tertiary)] hover:text-[var(--text-primary)] disabled:opacity-50"
                  title="Restore every file this turn changed"
                >
                  <RotateCcw size={11} strokeWidth={1.5} />
                  {reverting === message.turn_id ? 'reverting…' : 'Revert turn'}
                </button>
              ) : null}
            </div>
          ),
        )}

        {liveVisible ? (
          <div className="flex min-w-0 flex-col gap-1">
            {agent.reasoning ? <Reasoning text={agent.reasoning} live={agent.running} /> : null}
            <ToolTimeline tools={agent.tools} />
            {agent.content ? <Markdown text={agent.content} /> : null}
            {agent.running && !agent.content ? (
              <p className="text-[12px] text-[var(--text-tertiary)]">
                {agent.tools.length > 0 ? 'working…' : 'thinking…'}
              </p>
            ) : null}
          </div>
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
      </div>
    </div>
  )
}
