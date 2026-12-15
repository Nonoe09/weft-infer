// The MCP server form, extracted from the dialog so both files stay small.

import type { Dispatch, SetStateAction } from 'react'

import { Button, Field, TextInput } from '../../components/controls'
import { useI18n } from '../../i18n'

export interface McpFormState {
  id?: string
  name: string
  transport: 'stdio' | 'http'
  command: string
  args: string
  url: string
  env: string
  headers: string
  enabled: boolean
}

export const EMPTY_MCP_FORM: McpFormState = {
  name: '',
  transport: 'stdio',
  command: '',
  args: '',
  url: '',
  env: '',
  headers: '',
  enabled: true,
}

/** `KEY=VALUE` lines; an empty box means "keep whatever is stored". */
export function parsePairs(text: string): Record<string, string> | undefined {
  const lines = text
    .split('\n')
    .map((line) => line.trim())
    .filter((line) => line.length > 0 && line.includes('='))
  if (lines.length === 0) return undefined
  const out: Record<string, string> = {}
  for (const line of lines) {
    const at = line.indexOf('=')
    out[line.slice(0, at).trim()] = line.slice(at + 1).trim()
  }
  return out
}

const textareaClass =
  'scroll-y w-full resize-none rounded-[var(--radius-sm)] border border-[var(--border-subtle)] bg-[var(--bg-elevated)] px-2 py-1 font-mono text-[11px] outline-none focus:border-[var(--border-strong)]'

export function McpForm({
  form,
  setForm,
  busy,
  onSave,
  onReset,
}: {
  form: McpFormState
  setForm: Dispatch<SetStateAction<McpFormState>>
  busy: boolean
  onSave: () => void
  onReset: () => void
}) {
  const { t } = useI18n()
  return (
    <div className="space-y-2">
      <div className="grid grid-cols-1 gap-2 sm:grid-cols-2">
        <Field label={t('Name')}>
          <TextInput
            value={form.name}
            placeholder="filesystem"
            onChange={(event) => setForm({ ...form, name: event.target.value })}
          />
        </Field>
        <Field label={t('Transport')}>
          <select
            aria-label={t('Transport')}
            value={form.transport}
            onChange={(event) =>
              setForm({ ...form, transport: event.target.value === 'http' ? 'http' : 'stdio' })
            }
            className="h-7 w-full rounded-[var(--radius-sm)] border border-[var(--border-subtle)] bg-[var(--bg-elevated)] px-2 text-[12px] text-[var(--text-primary)] outline-none focus:border-[var(--border-strong)]"
          >
            <option value="stdio">{t('stdio (command)')}</option>
            <option value="http">{t('HTTP (Streamable)')}</option>
          </select>
        </Field>
        {form.transport === 'stdio' ? (
          <>
            <Field label={t('Command')}>
              <TextInput
                value={form.command}
                placeholder="npx"
                onChange={(event) => setForm({ ...form, command: event.target.value })}
              />
            </Field>
            <Field label={t('Arguments')} hint={t('space separated')}>
              <TextInput
                value={form.args}
                placeholder="-y @modelcontextprotocol/server-filesystem /tmp"
                onChange={(event) => setForm({ ...form, args: event.target.value })}
              />
            </Field>
          </>
        ) : (
          <div className="sm:col-span-2">
            <Field label={t('URL')} hint="https://host/mcp">
              <TextInput
                value={form.url}
                placeholder="http://127.0.0.1:3001/mcp"
                onChange={(event) => setForm({ ...form, url: event.target.value })}
              />
            </Field>
          </div>
        )}
        <div className="sm:col-span-2">
          <Field label={t('Environment')} hint={t('KEY=VALUE per line; blank keeps stored values')}>
            <textarea
              value={form.env}
              rows={2}
              placeholder="TOKEN=…"
              onChange={(event) => setForm({ ...form, env: event.target.value })}
              className={textareaClass}
            />
          </Field>
        </div>
        <div className="sm:col-span-2">
          <Field label={t('Headers')} hint={t('KEY=VALUE per line; http only')}>
            <textarea
              value={form.headers}
              rows={2}
              placeholder="Authorization=Bearer …"
              onChange={(event) => setForm({ ...form, headers: event.target.value })}
              className={textareaClass}
            />
          </Field>
        </div>
        <label className="flex items-center gap-2 text-[11px] text-[var(--text-secondary)]">
          <input
            type="checkbox"
            checked={form.enabled}
            onChange={(event) => setForm({ ...form, enabled: event.target.checked })}
          />
          {t('enabled (tools are offered to the agent)')}
        </label>
      </div>
      <div className="flex justify-end gap-2">
        <Button variant="ghost" onClick={onReset}>
          {t('New')}
        </Button>
        <Button variant="primary" disabled={busy} onClick={onSave}>
          {form.id ? t('Save changes') : t('Add server')}
        </Button>
      </div>
    </div>
  )
}
