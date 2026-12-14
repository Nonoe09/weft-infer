// Tool calls as woven nodes: a status dot, a readable action, its target and duration.
import { ChevronRight, FilePen, FolderTree, ImageIcon, Search, Terminal, Video, Wrench } from 'lucide-react'
import { useState } from 'react'

import type { ToolView } from '../../api/desktop'
import { useI18n, type MessageKey } from '../../i18n'
import { MediaArtifactCard } from '../desktop/MediaArtifacts'
import { DiffView } from './DiffView'

const NAMES: Record<string, MessageKey> = {
  run_shell: 'tool.run_shell',
  write_file: 'tool.write_file',
  edit_file: 'tool.edit_file',
  list_dir: 'tool.list_dir',
  search_files: 'tool.search_files',
  project_context: 'tool.project_context',
  generate_image: 'tool.generate_image',
  generate_video: 'tool.generate_video',
}

function icon(name: string) {
  if (name === 'run_shell') return <Terminal size={11} strokeWidth={1.7} />
  if (name === 'edit_file' || name === 'write_file') return <FilePen size={11} strokeWidth={1.7} />
  if (name === 'search_files') return <Search size={11} strokeWidth={1.7} />
  if (name === 'list_dir' || name === 'project_context') return <FolderTree size={11} strokeWidth={1.7} />
  if (name === 'generate_image') return <ImageIcon size={11} strokeWidth={1.7} />
  if (name === 'generate_video') return <Video size={11} strokeWidth={1.7} />
  return <Wrench size={11} strokeWidth={1.7} />
}

function Tone({ status }: { status: string }) {
  if (status === 'ok') return <span className="loom-dot ok" />
  if (status === 'error') return <span className="loom-dot bad" />
  if (status === 'rejected') return <span className="loom-dot warn" />
  return <span className="loom-dot warn pulse-dot" />
}

function duration(ms: number): string {
  if (!ms) return ''
  return ms >= 1000 ? `${(ms / 1000).toFixed(1)}s` : `${ms}ms`
}

function ToolNode({ tool }: { tool: ToolView }) {
  const { t } = useI18n()
  const [open, setOpen] = useState(Boolean(tool.diff) || tool.status !== 'ok')
  const hasBody = Boolean(tool.diff) || tool.output.trim().length > 0
  const media = tool.media ?? null
  const key = NAMES[tool.name]

  return (
    <div className="loom-node" data-live={tool.status !== 'ok'}>
      <button type="button" onClick={() => setOpen((value) => !value)} aria-expanded={open} className="loom-node-head">
        <ChevronRight
          size={10}
          strokeWidth={1.8}
          className="flex-none text-[var(--text-tertiary)] transition-transform"
          style={{ transform: open ? 'rotate(90deg)' : 'none' }}
        />
        <span className="flex-none text-[var(--accent)]">{icon(tool.name)}</span>
        <span className="loom-node-title">{key ? t(key) : tool.name}</span>
        <span className="loom-node-target">{tool.args_summary}</span>
        <Tone status={tool.status} />
        <span className="tnum flex-none text-[9px] text-[var(--text-tertiary)]" data-no-i18n>
          {duration(tool.duration_ms)}
        </span>
      </button>
      {open && hasBody ? (
        <div className="loom-node-body scroll-y max-h-[340px]">
          {tool.diff ? <DiffView diff={tool.diff.diff} added={tool.diff.added} removed={tool.diff.removed} /> : null}
          {tool.output.trim().length > 0 ? (
            <pre className="max-h-[220px] overflow-x-auto whitespace-pre-wrap font-mono text-[10.5px] leading-[1.55] break-words text-[var(--text-secondary)]">
              {tool.output}
            </pre>
          ) : null}
        </div>
      ) : null}
      {media ? (
        <div className="loom-node-body">
          <MediaArtifactCard artifact={media} />
        </div>
      ) : null}
    </div>
  )
}

export function ToolTimeline({ tools }: { tools: ToolView[] }) {
  if (tools.length === 0) return null
  return (
    <div className="flex flex-col">
      {tools.map((tool) => (
        <ToolNode key={tool.id} tool={tool} />
      ))}
    </div>
  )
}
