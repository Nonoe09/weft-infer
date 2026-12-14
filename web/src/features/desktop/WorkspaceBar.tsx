// Workspace header: bind a folder, choose one of the three permission modes, and inspect
// the stack summary (git state, build markers, docs) without leaving the chat.
//
// Without a folder the session is pure chat and every tool is off, so the mode capsule is
// dimmed and clicking it opens the folder picker: a silent "Ask" pill would suggest file
// access that does not exist. The tool badge makes the active tool count explicit.

import { FolderOpen, ImagePlus, Layers, SlidersHorizontal, Wrench, X } from 'lucide-react'
import { useEffect, useState } from 'react'

import { desktop, type PermissionMode } from '../../api/desktop'
import { Badge, Button } from '../../components/controls'
import { Modal } from '../../components/Modal'
import { useStore } from '../../stores/createStore'
import { bindWorkspace, caps, desktopStore, setPermission, unbindWorkspace } from '../../stores/desktop'
import { McpDialog } from './McpDialog'
import { MediaDialog } from './MediaDialog'
import { SessionParamsDialog } from './SessionParamsDialog'

const MODES: { id: PermissionMode; label: string; hint: string }[] = [
  { id: 'plan', label: 'Plan', hint: 'Read-only: investigate, propose a patch, change nothing' },
  { id: 'ask', label: 'Ask', hint: 'Reads run freely; every write and shell command waits for approval' },
  { id: 'auto_edit', label: 'Auto-Edit', hint: 'Writes apply with snapshots; shell commands still ask' },
]

function folderName(root: string): string {
  const parts = root.split(/[\\/]/).filter(Boolean)
  return parts[parts.length - 1] ?? root
}

export function WorkspaceBar() {
  const { session, workspace } = useStore(desktopStore)
  const [summaryOpen, setSummaryOpen] = useState(false)
  const [paramsOpen, setParamsOpen] = useState(false)
  const [toolsOpen, setToolsOpen] = useState(false)
  const [mcpOpen, setMcpOpen] = useState(false)
  const [mediaOpen, setMediaOpen] = useState(false)
  const [tools, setTools] = useState<string[]>([])
  const bound = Boolean(session?.workspace_root)
  const mode = session?.permission_mode ?? 'ask'

  useEffect(() => {
    let cancelled = false
    if (!session) {
      setTools([])
      return
    }
    // The list is a pure function of the mode, and it is the same list the engine gets.
    void desktop.tools(mode).then(
      (names) => {
        if (!cancelled) setTools(names)
      },
      () => {
        if (!cancelled) setTools([])
      },
    )
    return () => {
      cancelled = true
    }
  }, [session, mode])

  if (!session) return null

  const choose = (next: PermissionMode): void => {
    if (!bound) {
      // Nothing to permit yet: the picker is the useful action here.
      void bindWorkspace()
      return
    }
    void setPermission(next)
  }

  return (
    <div className="flex h-9 flex-none items-center gap-2 border-b border-[var(--border-subtle)] bg-[var(--bg-surface)] px-2">
      <Button
        variant="ghost"
        onClick={() => void bindWorkspace()}
        icon={<FolderOpen size={13} strokeWidth={1.5} />}
        title={session.workspace_root || 'Bind a local folder as the agent workspace'}
      >
        <span className="max-w-[220px] truncate">
          {session.workspace_root ? folderName(session.workspace_root) : 'Bind workspace'}
        </span>
      </Button>

      {bound ? (
        <button
          type="button"
          onClick={() => void unbindWorkspace()}
          title="Unbind the folder and continue in pure chat (file and shell tools off)"
          aria-label="Unbind workspace"
          className="inline-flex h-6 w-6 flex-none items-center justify-center rounded-full text-[var(--text-tertiary)] hover:bg-[var(--bg-elevated)] hover:text-[var(--text-primary)]"
        >
          <X size={12} strokeWidth={1.5} />
        </button>
      ) : null}

      <span className="h-4 w-px flex-none bg-[var(--border-subtle)]" />

      <div
        role="group"
        aria-label="Permission mode"
        title={bound ? undefined : 'Bind a workspace folder first: tools stay off in pure chat'}
        className={`flex flex-none items-center rounded-full border border-[var(--border-subtle)] bg-[var(--bg-elevated)] p-0.5 ${
          bound ? '' : 'opacity-45'
        }`}
      >
        {MODES.map((entry) => (
          <button
            key={entry.id}
            type="button"
            title={bound ? entry.hint : 'Bind a workspace folder first'}
            aria-pressed={mode === entry.id}
            aria-disabled={!bound}
            onClick={() => choose(entry.id)}
            className={`h-5 rounded-full px-2 text-[10px] font-medium transition-colors ${
              mode === entry.id
                ? 'bg-[var(--accent)] text-[var(--text-inverse)]'
                : 'text-[var(--text-secondary)] hover:text-[var(--text-primary)]'
            } ${bound ? '' : 'cursor-pointer'}`}
          >
            {entry.label}
          </button>
        ))}
      </div>

      <div className="flex-1" />
      {workspace ? (
        <Badge tone="neutral" title={workspace.root}>
          {workspace.entries} entries
        </Badge>
      ) : null}
      <button
        type="button"
        onClick={() => setToolsOpen(true)}
        title={tools.length > 0 ? tools.join('\n') : 'No tools: bind a folder to enable them'}
        className="inline-flex flex-none items-center gap-1 rounded-full border border-[var(--border-subtle)] px-2 py-0.5 text-[10px] text-[var(--text-tertiary)] hover:text-[var(--text-primary)]"
      >
        <Wrench size={10} strokeWidth={1.5} />
        {tools.length} tools
      </button>
      <Button
        variant="ghost"
        onClick={() => setMcpOpen(true)}
        icon={<Wrench size={13} strokeWidth={1.5} />}
        title="MCP servers: external tools the agent may call"
      >
        MCP
      </Button>
      {caps.localMedia ? (
        <Button
          variant="ghost"
          onClick={() => setMediaOpen(true)}
          icon={<ImagePlus size={13} strokeWidth={1.5} />}
          title="Image and video providers: OpenAI Images, ComfyUI, async video, local sd.cpp"
        >
          Media
        </Button>
      ) : null}
      <Button
        variant="ghost"
        onClick={() => setParamsOpen(true)}
        icon={<SlidersHorizontal size={13} strokeWidth={1.5} />}
        title="Session model, system prompt and sampling parameters"
      >
        Params
      </Button>
      <Button
        variant="ghost"
        onClick={() => setSummaryOpen(true)}
        disabled={!session.workspace_root}
        icon={<Layers size={13} strokeWidth={1.5} />}
        title="Workspace stack summary"
      >
        Stack
      </Button>

      <SessionParamsDialog open={paramsOpen} onClose={() => setParamsOpen(false)} />
      <McpDialog open={mcpOpen} onClose={() => setMcpOpen(false)} />
      <MediaDialog open={mediaOpen} onClose={() => setMediaOpen(false)} />

      <Modal open={toolsOpen} title="Tools in this mode" onClose={() => setToolsOpen(false)} width={420}>
        {tools.length === 0 ? (
          <p className="text-[11px] text-[var(--text-tertiary)]">
            No tools are advertised: this session is pure chat. Bind a folder to enable them.
          </p>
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

      <Modal open={summaryOpen} title="Workspace summary" onClose={() => setSummaryOpen(false)} width={560}>
        <div className="space-y-2 text-[11px]">
          <p className="break-all font-mono text-[var(--text-secondary)]">{workspace?.root ?? session.workspace_root}</p>
          <div>
            <p className="mb-1 text-[10px] uppercase tracking-[0.06em] text-[var(--text-tertiary)]">Stack</p>
            <ul className="space-y-0.5">
              {(workspace?.stack ?? []).map((entry) => (
                <li key={entry} className="text-[var(--text-primary)]">
                  · {entry}
                </li>
              ))}
              {(workspace?.stack ?? []).length === 0 ? (
                <li className="text-[var(--text-tertiary)]">no build marker detected</li>
              ) : null}
            </ul>
          </div>
          <div>
            <p className="mb-1 text-[10px] uppercase tracking-[0.06em] text-[var(--text-tertiary)]">
              Git {workspace?.git_branch ? `· ${workspace.git_branch}` : ''}
            </p>
            {(workspace?.git_status ?? []).length === 0 ? (
              <p className="text-[var(--text-tertiary)]">clean or not a repository</p>
            ) : (
              <pre className="scroll-y max-h-[180px] overflow-x-auto font-mono text-[10px] text-[var(--text-secondary)]">
                {workspace?.git_status.join('\n')}
              </pre>
            )}
          </div>
          <div>
            <p className="mb-1 text-[10px] uppercase tracking-[0.06em] text-[var(--text-tertiary)]">Docs</p>
            <p className="text-[var(--text-secondary)]">
              {(workspace?.docs ?? []).join(' · ') || 'none'}
            </p>
          </div>
        </div>
      </Modal>
    </div>
  )
}
