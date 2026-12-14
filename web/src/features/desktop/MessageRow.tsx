// One persisted desktop transcript row, extracted from DesktopChat to stay in budget.
import type { AgentMessage, ToolView, TurnState } from '../../api/desktop'
import { Markdown } from '../../components/Markdown'
import { ToolTimeline } from '../agent/ToolTimeline'
import { MessageAttachments } from './MediaArtifacts'
import { AssistantActions } from './MessageActions'
import { Reasoning } from './Reasoning'

export function MessageRow({
  message,
  tools,
  turnState,
  reverting,
  canRegenerate,
  onRegenerate,
  onRevert,
}: {
  message: AgentMessage
  tools: ToolView[]
  turnState: TurnState | undefined
  reverting: boolean
  canRegenerate: boolean
  onRegenerate: () => void
  onRevert: () => void
}) {
  if (message.role === 'user') {
    return (
      <div className="flex flex-col items-end gap-1.5">
        <div className="loom-user">{message.content}</div>
        <MessageAttachments items={message.attachments ?? []} />
      </div>
    )
  }
  return (
    <div className="loom-assistant">
      {message.reasoning_content || tools.length > 0 ? (
        <div className="loom-thread">
          {message.reasoning_content ? (
            <div className="loom-node">
              <Reasoning text={message.reasoning_content} live={false} turnId={message.turn_id} />
            </div>
          ) : null}
          <ToolTimeline tools={tools} />
        </div>
      ) : null}
      {message.content ? <Markdown text={message.content} /> : null}
      <MessageAttachments items={message.attachments ?? []} />
      <AssistantActions
        markdown={message.content}
        canRegenerate={canRegenerate}
        onRegenerate={onRegenerate}
        turnId={message.turn_id || undefined}
        reverted={turnState?.reverted ?? false}
        reverting={reverting}
        onRevert={message.turn_id ? onRevert : undefined}
      />
    </div>
  )
}
