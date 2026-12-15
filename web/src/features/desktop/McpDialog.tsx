// MCP server manager: list, enable/disable, delete, and a real "test" that runs the
// handshake and reports the discovered tools. Secrets are written once and never echoed
// back; a blank field keeps what is already stored.

import { useEffect, useState } from 'react'

import { desktop, type McpInput, type McpServer, type McpTestReport } from '../../api/desktop'
import { Badge, Button } from '../../components/controls'
import { Modal } from '../../components/Modal'
import { useI18n } from '../../i18n'
import { EMPTY_MCP_FORM, McpForm, parsePairs, type McpFormState } from './McpForm'

export function McpDialog({ open, onClose }: { open: boolean; onClose: () => void }) {
  const { t } = useI18n()
  const [servers, setServers] = useState<McpServer[]>([])
  const [form, setForm] = useState<McpFormState>(EMPTY_MCP_FORM)
  const [busy, setBusy] = useState(false)
  const [error, setError] = useState('')
  const [report, setReport] = useState<McpTestReport | null>(null)

  const load = async (): Promise<void> => {
    try {
      setServers(await desktop.mcp.list())
      setError('')
    } catch (err) {
      setError(err instanceof Error ? err.message : String(err))
    }
  }

  useEffect(() => {
    if (open) void load()
  }, [open])

  const edit = (server: McpServer): void => {
    setReport(null)
    setForm({
      id: server.id,
      name: server.name,
      transport: server.transport,
      command: server.command,
      args: server.args.join(' '),
      url: server.url,
      env: server.env_keys.length > 0 ? `${server.env_keys.join('=\n')}=` : '',
      headers: '',
      enabled: server.enabled,
    })
  }

  const save = async (): Promise<void> => {
    if (form.name.trim().length === 0) return
    setBusy(true)
    const input: McpInput = {
      id: form.id,
      name: form.name.trim(),
      transport: form.transport,
      command: form.command.trim(),
      args: form.args.split(/\s+/).filter(Boolean),
      url: form.url.trim(),
      env: parsePairs(form.env),
      headers: parsePairs(form.headers),
      enabled: form.enabled,
    }
    try {
      await desktop.mcp.save(input)
      setForm(EMPTY_MCP_FORM)
      setReport(null)
      await load()
    } catch (err) {
      setError(err instanceof Error ? err.message : String(err))
    } finally {
      setBusy(false)
    }
  }

  const test = async (id: string): Promise<void> => {
    setBusy(true)
    setReport(await desktop.mcp.test(id))
    setBusy(false)
  }

  const remove = async (id: string): Promise<void> => {
    await desktop.mcp.remove(id)
    if (form.id === id) setForm(EMPTY_MCP_FORM)
    await load()
  }

  const toggle = async (server: McpServer): Promise<void> => {
    await desktop.mcp.save({
      id: server.id,
      name: server.name,
      transport: server.transport,
      enabled: !server.enabled,
    })
    await load()
  }

  return (
    <Modal open={open} title={t('MCP servers')} onClose={onClose} width={640}>
      <div className="space-y-3">
        <ul className="space-y-1">
          {servers.length === 0 ? (
            <li className="text-[11px] text-[var(--text-tertiary)]">
              {t('No servers yet. A stdio server runs a command; an http server is a Streamable HTTP URL.')}
            </li>
          ) : null}
          {servers.map((server) => (
            <li
              key={server.id}
              className={`flex items-center gap-2 rounded-[var(--radius-sm)] border px-2 py-1.5 ${
                form.id === server.id
                  ? 'border-[var(--border-strong)] bg-[var(--bg-elevated)]'
                  : 'border-transparent hover:bg-[var(--bg-hover)]'
              }`}
            >
              <button type="button" className="min-w-0 flex-1 text-left" onClick={() => edit(server)}>
                <span className="flex items-center gap-1.5">
                  <span className="truncate text-[12px]">{server.name}</span>
                  <Badge tone="neutral">{server.transport}</Badge>
                  {server.has_secrets ? <Badge tone="approx">{t('secrets')}</Badge> : null}
                  {!server.enabled ? <Badge tone="error">{t('off')}</Badge> : null}
                </span>
                <span className="block truncate font-mono text-[10px] text-[var(--text-tertiary)]">
                  {server.transport === 'stdio'
                    ? `${server.command} ${server.args.join(' ')}`
                    : server.url}
                </span>
              </button>
              <Button variant="ghost" disabled={busy} onClick={() => void test(server.id)}>
                {t('Test')}
              </Button>
              <Button variant="ghost" onClick={() => void toggle(server)}>
                {server.enabled ? t('Disable') : t('Enable')}
              </Button>
              <Button variant="ghost" onClick={() => void remove(server.id)} title={t('Delete server')}>
                {t('Delete')}
              </Button>
            </li>
          ))}
        </ul>

        {report ? (
          <div className="rounded-[var(--radius-sm)] border border-[var(--border-subtle)] bg-[var(--bg-canvas)] px-2 py-1.5 text-[11px]">
            <div className="flex items-center gap-2">
              <Badge tone={report.ok ? 'exact' : 'error'}>
                {report.ok ? t('connected') : t('failed')}
              </Badge>
              <span className="tnum text-[var(--text-secondary)]">{report.latency_ms} ms</span>
              <span className="truncate text-[var(--text-tertiary)]">
                {report.ok ? t('{n} tools', { n: report.tools.length }) : report.error}
              </span>
            </div>
            {report.ok && report.tools.length > 0 ? (
              <p className="mt-1 truncate font-mono text-[10px] text-[var(--text-tertiary)]">
                {report.tools.join(' · ')}
              </p>
            ) : null}
          </div>
        ) : null}

        <McpForm
          form={form}
          setForm={setForm}
          busy={busy}
          onSave={() => void save()}
          onReset={() => setForm(EMPTY_MCP_FORM)}
        />

        {error ? <p className="text-[11px] text-[var(--error-text)]">{error}</p> : null}
      </div>
    </Modal>
  )
}
