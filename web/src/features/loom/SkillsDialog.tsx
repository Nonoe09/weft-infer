// Skills manager: two-level list (workspace overrides global), enable toggle, and a
// plain SKILL.md editor with a starter template.
import { useEffect, useState } from 'react'
import { desktop, type SkillView } from '../../api/desktop'
import { Badge, Button, Field, Select, TextInput } from '../../components/controls'
import { Modal } from '../../components/Modal'
import { useI18n } from '../../i18n'
import { useStore } from '../../stores/createStore'
import { desktopStore } from '../../stores/desktop'
interface FormState {
  name: string
  description: string
  body: string
  scope: 'global' | 'workspace'
  enabled: boolean
  existing: boolean
}
const TEMPLATE = '# New skill\n\nWhen to use this skill:\n\nSteps:\n1. '
export function SkillsDialog({ open, onClose }: { open: boolean; onClose: () => void }) {
  const { workspace } = useStore(desktopStore)
  const root = workspace?.root ?? ''
  const { t, locale } = useI18n()
  const [items, setItems] = useState<SkillView[]>([])
  const [form, setForm] = useState<FormState | null>(null)
  const [busy, setBusy] = useState(false)
  const [error, setError] = useState('')
  const describe = (err: unknown): string => (err instanceof Error ? err.message : String(err))
  const reload = async (pick?: string): Promise<void> => {
    try {
      const rows = await desktop.skills.list(root)
      setItems(rows)
      setError('')
      if (pick) {
        const detail = await desktop.skills.read(pick, root)
        setForm({
          name: detail.name,
          description: detail.description,
          body: detail.body,
          scope: detail.scope,
          enabled: detail.enabled,
          existing: true,
        })
      }
    } catch (err) {
      setError(describe(err))
    }
  }
  useEffect(() => {
    if (open) {
      setForm(null)
      void reload()
    }
  }, [open, root])
  const select = async (name: string): Promise<void> => {
    try {
      const detail = await desktop.skills.read(name, root)
      setForm({
        name: detail.name,
        description: detail.description,
        body: detail.body,
        scope: detail.scope,
        enabled: detail.enabled,
        existing: true,
      })
      setError('')
    } catch (err) {
      setError(describe(err))
    }
  }
  const startNew = (): void => {
    setForm({
      name: '',
      description: '',
      body: locale === 'zh-CN' ? '# 新技能\n\n何时使用此技能：\n\n步骤：\n1. ' : TEMPLATE,
      scope: root ? 'workspace' : 'global',
      enabled: true,
      existing: false,
    })
    setError('')
  }
  const save = async (): Promise<void> => {
    if (!form || !form.name.trim()) {
      setError(t('Skill name is required.'))
      return
    }
    setBusy(true)
    try {
      const saved = await desktop.skills.save(
        {
          scope: form.scope,
          name: form.name.trim(),
          description: form.description.trim(),
          body: form.body,
          enabled: form.enabled,
        },
        root,
      )
      window.dispatchEvent(new CustomEvent('weft:skills-changed'))
      setForm({ ...form, name: saved.name, existing: true })
      await reload(saved.name)
    } catch (err) {
      setError(describe(err))
    } finally {
      setBusy(false)
    }
  }
  const remove = async (): Promise<void> => {
    if (!form?.existing) return
    setBusy(true)
    try {
      await desktop.skills.remove(form.scope, form.name, root)
      window.dispatchEvent(new CustomEvent('weft:skills-changed'))
      setForm(null)
      await reload()
    } catch (err) {
      setError(describe(err))
    } finally {
      setBusy(false)
    }
  }
  const toggle = async (skill: SkillView): Promise<void> => {
    try {
      await desktop.skills.toggle(skill.name, !skill.enabled, root)
      window.dispatchEvent(new CustomEvent('weft:skills-changed'))
      await reload(form?.existing && form.name === skill.name ? skill.name : undefined)
    } catch (err) {
      setError(describe(err))
    }
  }
  return (
    <Modal open={open} title={t('Skills')} onClose={onClose} width={640}>
      <div className="space-y-3">
        <div className="flex flex-wrap items-center justify-between gap-2">
          <p className="min-w-0 flex-1 text-[11px] text-[var(--text-tertiary)]">
            {t('Skills load on demand with load_skill or /name in the composer.')}
          </p>
          <Button variant="secondary" onClick={startNew}>
            {t('New skill')}
          </Button>
        </div>
        <ul className="scroll-y max-h-[190px] space-y-1">
          {items.length === 0 ? (
            <li className="text-[11px] text-[var(--text-tertiary)]">{t('No skills yet.')}</li>
          ) : null}
          {items.map((skill) => (
            <li
              key={`${skill.scope}:${skill.name}`}
              className={`flex min-w-0 items-center gap-2 rounded-[var(--radius-sm)] px-2 py-1.5 ${
                form?.name === skill.name && form.existing
                  ? 'bg-[var(--bg-elevated)]'
                  : 'hover:bg-[var(--bg-hover)]'
              }`}
            >
              <button
                type="button"
                className="min-w-0 flex-1 text-left"
                onClick={() => void select(skill.name)}
              >
                <span className="flex min-w-0 items-center gap-1.5">
                  <span className="truncate font-mono text-[11px]">/{skill.name}</span>
                  <Badge tone={skill.scope === 'workspace' ? 'accent' : 'neutral'}>
                    {skill.scope === 'workspace' ? t('Workspace') : t('Global')}
                  </Badge>
                  {!skill.enabled ? <Badge tone="error">{t('Disabled')}</Badge> : null}
                </span>
                <span className="block truncate text-[10px] text-[var(--text-tertiary)]">
                  {skill.description || '—'}
                </span>
              </button>
              <Button variant="ghost" disabled={busy} onClick={() => void toggle(skill)}>
                {skill.enabled ? t('Disable') : t('Enable')}
              </Button>
            </li>
          ))}
        </ul>
        {form ? (
          <div className="space-y-2.5 rounded-[var(--radius-md)] bg-[var(--bg-wash)] p-3">
            <div className="grid gap-2.5 sm:grid-cols-2">
              <Field label={t('Name')}>
                <TextInput
                  value={form.name}
                  readOnly={form.existing}
                  placeholder="paper-brief"
                  onChange={(event) => setForm({ ...form, name: event.target.value })}
                />
              </Field>
              <Field label={t('Scope')}>
                <Select
                  value={form.scope}
                  disabled={form.existing || !root}
                  onChange={(event) =>
                    setForm({ ...form, scope: event.target.value as 'global' | 'workspace' })
                  }
                >
                  <option value="global">{t('Global')}</option>
                  <option value="workspace">{t('Workspace')}</option>
                </Select>
              </Field>
            </div>
            <Field label={t('Description')}>
              <TextInput
                value={form.description}
                placeholder={t('One line shown in the skill index')}
                onChange={(event) => setForm({ ...form, description: event.target.value })}
              />
            </Field>
            <Field label={t('SKILL.md body')} hint={t('Up to 64 KB')}>
              <textarea
                value={form.body}
                rows={9}
                spellCheck={false}
                onChange={(event) => setForm({ ...form, body: event.target.value })}
                className="scroll-y w-full min-w-0 resize-y rounded-[var(--radius-sm)] border-0 bg-[var(--bg-surface)] px-2.5 py-2 font-mono text-[11px] leading-relaxed text-[var(--text-primary)] outline-none"
              />
            </Field>
            <div className="flex flex-wrap items-center gap-2">
              <label className="flex items-center gap-1.5 text-[11px] text-[var(--text-secondary)]">
                <input
                  type="checkbox"
                  checked={form.enabled}
                  onChange={(event) => setForm({ ...form, enabled: event.target.checked })}
                />
                {t('Enabled')}
              </label>
              <span className="flex-1" />
              {form.existing ? (
                <Button variant="ghost" disabled={busy} onClick={() => void remove()}>
                  {t('Delete')}
                </Button>
              ) : null}
              <Button variant="primary" disabled={busy} onClick={() => void save()}>
                {t('Save')}
              </Button>
            </div>
          </div>
        ) : null}
        {error ? (
          <p className="break-words text-[11px] text-[var(--error-text)]">{error}</p>
        ) : null}
      </div>
    </Modal>
  )
}
