// The agent's tool calls as a compact, expandable stream. edit_file/write_file show the
// unified diff inline; everything else shows its truncated output.

import { ChevronRight, FilePen, FolderTree, ImageIcon, Search, Terminal, Video, Wrench } from 'lucide-react'
import { useState } from 'react'

import type { ToolView } from '../../api/desktop'
import { Badge, type BadgeProps } from '../../components/controls'
import { MediaArtifactCard } from '../desktop/MediaArtifacts'
import { DiffView } from './DiffView'

function icon(name: string) {
  if (name === 'run_shell') return <Terminal size={12} strokeWidth={1.5} />
  if (name === 'edit_file' || name === 'write_file') return <FilePen size={12} strokeWidth={1.5} />
  if (name === 'search_files') return <Search size={12} strokeWidth={1.5} />
  if (name === 'list_dir' || name === 'project_context') return <FolderTree size={12} strokeWidth={1.5} />
  if (name === 'generate_image') return <ImageIcon size={12} strokeWidth={1.5} />
  if (name === 'generate_video') return <Video size={12} strokeWidth={1.5} />
  return <Wrench size={12} strokeWidth={1.5} />
}

function statusTone(status: string): BadgeProps['tone'] {
  if (status === 'ok') return 'exact'
  if (status === 'rejected') return 'approx'
  if (status === 'error') return 'error'
  return 'neutral'
}

function decisionLabel(decision: string): string {
  if (decision === 'approved') return 'approved'
  if (decision === 'rejected') return 'rejected'
  if (decision === 'trusted') return 'trusted'
  if (decision === 'plan') return 'plan'
  return 'auto'
}

function ToolCard({ tool }: { tool: ToolView }) {
  const [open, setOpen] = useState(Boolean(tool.diff) || tool.status !== 'ok')
  const hasBody = Boolean(tool.diff) || tool.output.trim().length > 0
  const media = tool.media ?? null
  return (
    <div className="min-w-0 overflow-hidden rounded-[var(--radius-sm)] border border-[var(--border-strong)] bg-[var(--bg-canvas)]">
      <button
        type="button"
        onClick={() => setOpen((value) => !value)}
        aria-expanded={open}
        className="flex w-full items-center gap-1.5 px-2 py-1 text-left hover:bg-[var(--bg-hover)]"
      >
        <ChevronRight
          size={11}
          strokeWidth={1.5}
          className="flex-none text-[var(--text-tertiary)] transition-transform"
          style={{ transform: open ? 'rotate(90deg)' : 'none' }}
        />
        <span className="flex-none text-[var(--chart-2)]">{icon(tool.name)}</span>
        <span className="flex-none font-mono text-[11px] text-[var(--text-primary)]">{tool.name}</span>
        <span className="min-w-0 flex-1 truncate font-mono text-[10px] text-[var(--text-tertiary)]">
          {tool.args_summary}
        </span>
        <Badge tone={statusTone(tool.status)}>{decisionLabel(tool.decision)}</Badge>
        <span className="tnum flex-none text-[10px] text-[var(--text-tertiary)]">{tool.duration_ms}ms</span>
      </button>
      {open && hasBody ? (
        <div className="scroll-y max-h-[340px] space-y-1.5 border-t border-[var(--border-subtle)] px-2 py-1.5">
          {tool.diff ? (
            <DiffView diff={tool.diff.diff} added={tool.diff.added} removed={tool.diff.removed} />
          ) : null}
          {tool.output.trim().length > 0 ? (
            <pre className="max-h-[220px] overflow-x-auto whitespace-pre-wrap font-mono text-[11px] leading-[1.5] break-words text-[var(--text-secondary)]">
              {tool.output}
            </pre>
          ) : null}
        </div>
      ) : null}
      {media ? (
        <div className="border-t border-[var(--border-subtle)] px-2 py-1.5">
          <MediaArtifactCard artifact={media} />
        </div>
      ) : null}
    </div>
  )
}

export function ToolTimeline({ tools }: { tools: ToolView[] }) {
  if (tools.length === 0) return null
  return (
    <div className="mb-2 flex flex-col gap-1">
      {tools.map((tool) => (
        <ToolCard key={tool.id} tool={tool} />
      ))}
    </div>
  )
}
