// Profile management: name, base_url, key, and a real connectivity probe that reports
// /health plus the advertised context_length from /v1/models.

import { useMemo, useState } from 'react'

import type { ProfileKind, ProfileProbe } from '../../api/desktop'
import { Badge, Button, Field, TextInput } from '../../components/controls'
import { Modal } from '../../components/Modal'
import { useI18n } from '../../i18n'
import { useStore } from '../../stores/createStore'
import { activateProfile, deleteProfile, desktopStore, probeProfile, saveProfile } from '../../stores/desktop'

const EMPTY = { name: '', baseUrl: '', apiKey: '', kind: 'weft' as ProfileKind, model: '' }

export function ProfileDialog({ open, onClose }: { open: boolean; onClose: () => void }) {
  const { profiles, activeProfileId } = useStore(desktopStore)
  const { t } = useI18n()
  const [editing, setEditing] = useState<string | null>(null)
  const [form, setForm] = useState(EMPTY)
  const [probe, setProbe] = useState<ProfileProbe | null>(null)
  const [busy, setBusy] = useState(false)
  const [confirmDelete, setConfirmDelete] = useState<string | null>(null)

  const target = useMemo(
    () => profiles.find((p) => p.id === (editing ?? activeProfileId)) ?? null,
    [profiles, editing, activeProfileId],
  )

  const reset = (): void => {
    setEditing(null)
    setForm(EMPTY)
    setProbe(null)
    setConfirmDelete(null)
  }

  const edit = (id: string): void => {
    const profile = profiles.find((p) => p.id === id)
    if (!profile) return
    setEditing(id)
    setForm({
      name: profile.name,
      baseUrl: profile.base_url,
      apiKey: '',
      kind: profile.kind,
      model: profile.default_model,
    })
    setProbe(null)
  }

  const runProbe = async (id: string): Promise<void> => {
    setBusy(true)
    setProbe(await probeProfile(id))
    setBusy(false)
  }

  const submit = async (): Promise<void> => {
    if (form.name.trim().length === 0 || form.baseUrl.trim().length === 0) return
    setBusy(true)
    const saved = await saveProfile({
      id: editing ?? undefined,
      name: form.name.trim(),
      base_url: form.baseUrl.trim(),
      api_key: form.apiKey.length > 0 ? form.apiKey : undefined,
      kind: form.kind,
      default_model: form.model.trim(),
    })
    setBusy(false)
    if (saved) {
      setEditing(saved.id)
      setForm({
        name: saved.name,
        baseUrl: saved.base_url,
        apiKey: '',
        kind: saved.kind,
        model: saved.default_model,
      })
      void runProbe(saved.id)
    }
  }

  return (
    <Modal
      open={open}
      title={t('Service profiles')}
      onClose={() => {
        reset()
        onClose()
      }}
      width={580}
      footer={
        <>
          <Button variant="ghost" onClick={reset}>
            {t('New')}
          </Button>
          <Button variant="primary" disabled={busy} onClick={() => void submit()}>
            {editing ? t('Save changes') : t('Add profile')}
          </Button>
        </>
      }
    >
      <div className="space-y-3">
        <div className="space-y-1">
          {profiles.length === 0 ? (
            <p className="text-[11px] text-[var(--text-tertiary)]">
              {t('Add the 102 workstation or a loopback weft serve endpoint.')}
            </p>
          ) : null}
          {profiles.map((profile) => (
            <div
              key={profile.id}
              className={`flex items-center gap-2 rounded-[var(--radius-sm)] border px-2 py-1.5 ${
                profile.id === editing
                  ? 'border-[var(--border-strong)] bg-[var(--bg-elevated)]'
                  : 'border-transparent hover:bg-[var(--bg-hover)]'
              }`}
            >
              <button type="button" onClick={() => edit(profile.id)} className="min-w-0 flex-1 text-left">
                <span className="flex items-center gap-1.5">
                  <span className="truncate text-[12px] text-[var(--text-primary)]">
                    {profile.name === 'Local weft' ? t('Local weft') : profile.name}
                  </span>
                  {profile.is_active ? <Badge tone="exact">{t('active')}</Badge> : null}
                  <Badge tone={profile.kind === 'weft' ? 'accent' : 'neutral'}>
                    {t(profile.kind === 'weft' ? 'weft' : 'openai')}
                  </Badge>
                  {profile.has_key ? <Badge tone="neutral">{t('key')}</Badge> : <Badge tone="approx">{t('no key')}</Badge>}
                </span>
                <span className="block truncate font-mono text-[10px] text-[var(--text-tertiary)]">
                  {profile.base_url}
                </span>
              </button>
              <Button
                variant="ghost"
                onClick={() => void activateProfile(profile.id)}
                disabled={profile.is_active}
                title={t('Use this profile for the current session')}
              >
                {t('Use')}
              </Button>
              <Button variant="ghost" disabled={busy} onClick={() => void runProbe(profile.id)}>
                {t('Test')}
              </Button>
              {confirmDelete === profile.id ? (
                <Button
                  variant="danger"
                  onClick={() => {
                    void deleteProfile(profile.id)
                    if (editing === profile.id) reset()
                    setConfirmDelete(null)
                  }}
                >
                  {t('Confirm')}
                </Button>
              ) : (
                <Button variant="ghost" onClick={() => setConfirmDelete(profile.id)} title={t('Delete profile')}>
                  {t('Delete')}
                </Button>
              )}
            </div>
          ))}
        </div>

        <div className="grid grid-cols-1 gap-2 sm:grid-cols-2">
          <Field label={t('Name')}>
            <TextInput
              value={form.name}
              placeholder="102 · RTX 3090"
              onChange={(event) => setForm({ ...form, name: event.target.value })}
            />
          </Field>
          <Field label={t('Service type')} hint={t('console or plain /v1')}>
            <select
              aria-label={t('Service type')}
              value={form.kind}
              onChange={(event) => setForm({ ...form, kind: event.target.value as ProfileKind })}
              className="h-7 w-full rounded-[var(--radius-sm)] border border-[var(--border-subtle)] bg-[var(--bg-elevated)] px-2 text-[12px] text-[var(--text-primary)] outline-none focus:border-[var(--border-strong)]"
            >
              <option value="weft">{t('Weft Engine')}</option>
              <option value="openai_compat">{t('OpenAI Compatible')}</option>
            </select>
          </Field>
          <Field label={t('Base URL')} hint="http(s)://host:port">
            <TextInput
              value={form.baseUrl}
              placeholder="http://192.168.1.102:8080"
              onChange={(event) => setForm({ ...form, baseUrl: event.target.value })}
            />
          </Field>
          <Field label={t('Default model')} hint={t('optional; first listed model otherwise')}>
            <TextInput
              value={form.model}
              placeholder={form.kind === 'weft' ? t('leave blank') : 'qwen2.5:7b'}
              onChange={(event) => setForm({ ...form, model: event.target.value })}
            />
          </Field>
          <div className="sm:col-span-2">
            <Field label={t('API key')} hint={t('blank keeps the stored key')}>
              <TextInput
                type="password"
                autoComplete="off"
                value={form.apiKey}
                placeholder={target?.has_key ? t('•••••••• (stored)') : 'sk-…'}
                onChange={(event) => setForm({ ...form, apiKey: event.target.value })}
              />
            </Field>
            {editing && target && form.baseUrl.trim() !== target.base_url && form.apiKey.length === 0 ? (
              <p className="mt-1 text-[10px] text-[var(--approx)]">
                {t('Changing the host clears the stored key. Enter the new server key to save it.')}
              </p>
            ) : null}
          </div>
        </div>

        {probe ? (
          <div className="rounded-[var(--radius-sm)] border border-[var(--border-subtle)] bg-[var(--bg-canvas)] px-2 py-1.5 text-[11px]">
            <div className="flex flex-wrap items-center gap-2">
              <Badge tone={probe.ok ? 'exact' : 'error'}>{probe.ok ? t('Reachable') : t('Unreachable')}</Badge>
              <span className="tnum text-[var(--text-secondary)]">{probe.latency_ms} ms</span>
              <span className="tnum text-[var(--text-secondary)]">
                {t('Context')} {probe.context_length.toLocaleString()}
              </span>
              <span className="min-w-0 flex-1 truncate text-[var(--text-tertiary)]">{probe.health.startsWith('ready') ? t('ready') + probe.health.slice(5) : probe.health.startsWith('v1/models') ? t('available') + probe.health.replace(/^v1\/models\s*·\s*/, ' ').replace(/\s*available$/, '') : probe.health}</span>
            </div>
            {probe.models.length > 0 ? (
              <p className="mt-1 truncate font-mono text-[10px] text-[var(--text-tertiary)]">
                {probe.models.join(' · ')}
              </p>
            ) : null}
            {probe.error ? <p className="mt-1 text-[10px] text-[var(--error-text)]">{probe.error}</p> : null}
          </div>
        ) : null}
      </div>
    </Modal>
  )
}
