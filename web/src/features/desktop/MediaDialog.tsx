// Media providers: list, configure, test, and the defaults that make the agent tools appear.
// One dialog, four ecosystems (OpenAI Images, ComfyUI, async video, local sd.cpp), no key
// ever echoed back — a blank field keeps whatever is stored.

import { useEffect, useState } from 'react'

import { desktop, type MediaProvider, type MediaTestReport } from '../../api/desktop'
import { Badge, Button, Field, TextInput } from '../../components/controls'
import { Modal } from '../../components/Modal'
import { useI18n } from '../../i18n'
import { useStore } from '../../stores/createStore'
import { desktopStore } from '../../stores/desktop'
import {
  generate,
  refreshProviders,
  removeProvider,
  saveProvider,
  useMedia,
  useSessionJobs,
} from '../../stores/media'
import { MediaJobCard } from './MediaJobCard'
import { EMPTY_MEDIA_FORM, MediaForm, type MediaFormState } from './MediaForm'
import { PRESETS } from './mediaPresets'

function edit(provider: MediaProvider): MediaFormState {
  const preset = PRESETS.find((entry) => entry.patch.adapter === provider.adapter)
  return {
    ...(preset ? { ...EMPTY_MEDIA_FORM, ...preset.patch } : EMPTY_MEDIA_FORM),
    id: provider.id,
    name: provider.name,
    adapter: provider.adapter,
    capability: provider.capability,
    base_url: provider.base_url,
    api_key: '',
    model: provider.model,
    workflow_json: '',
    binary_path: provider.binary_path,
    extra_json: provider.extra_json || '{}',
    enabled: provider.enabled,
    is_default_image: provider.is_default_image,
    is_default_video: provider.is_default_video,
  }
}

function QuickGenerate() {
  const { t } = useI18n()
  const { activeSessionId } = useStore(desktopStore)
  const jobs = useSessionJobs(activeSessionId)
  const [prompt, setPrompt] = useState('')
  const [kind, setKind] = useState<'image' | 'video'>('image')
  const busy = prompt.trim().length === 0 || !activeSessionId
  return (
    <div className="space-y-1.5">
      <div className="flex items-end gap-1.5">
        <Field label={t('Try it')}>
          <TextInput
            value={prompt}
            placeholder={t('a paper boat on a still pond')}
            onChange={(event) => setPrompt(event.target.value)}
          />
        </Field>
        <Button
          variant="ghost"
          onClick={() => setKind(kind === 'image' ? 'video' : 'image')}
          title={t('Switch the output kind')}
        >
          {kind === 'image' ? t('image') : t('video')}
        </Button>
        <Button
          variant="primary"
          disabled={busy}
          onClick={() => void generate(activeSessionId, kind, prompt.trim())}
        >
          {t('Generate')}
        </Button>
      </div>
      {jobs.slice(0, 3).map((job) => (
        <MediaJobCard key={job.id} job={job} />
      ))}
    </div>
  )
}

export function MediaDialog({ open, onClose }: { open: boolean; onClose: () => void }) {
  const { t } = useI18n()
  const { providers, error } = useMedia()
  const { activeSessionId } = useStore(desktopStore)
  const [form, setForm] = useState<MediaFormState>(EMPTY_MEDIA_FORM)
  const [busy, setBusy] = useState(false)
  const [reports, setReports] = useState<Record<string, MediaTestReport>>({})

  useEffect(() => {
    if (open) void refreshProviders()
  }, [open])

  const save = async (): Promise<void> => {
    setBusy(true)
    const ok = await saveProvider({
      id: form.id,
      name: form.name.trim(),
      adapter: form.adapter,
      capability: form.capability,
      base_url: form.base_url.trim(),
      // An empty field means "keep the stored key"; only a real value is sent.
      api_key: form.api_key.trim().length > 0 ? form.api_key : undefined,
      model: form.model.trim(),
      // Blank keeps the stored graph; `{}` clears it back to the built-in template.
      workflow_json: form.workflow_json.trim().length > 0 ? form.workflow_json : undefined,
      binary_path: form.binary_path.trim(),
      extra_json: form.extra_json.trim() || '{}',
      enabled: form.enabled,
      is_default_image: form.is_default_image,
      is_default_video: form.is_default_video,
    })
    setBusy(false)
    if (ok) setForm(EMPTY_MEDIA_FORM)
  }

  const test = async (id: string): Promise<void> => {
    setBusy(true)
    try {
      const report = await desktop.media.testProvider(id)
      setReports((current) => ({ ...current, [id]: report }))
    } catch (err) {
      const message = err instanceof Error ? err.message : String(err)
      setReports((current) => ({
        ...current,
        [id]: { ok: false, adapter: '', detail: '', latency_ms: 0, error: message },
      }))
    }
    setBusy(false)
  }

  return (
    <Modal open={open} title={t('Media providers')} onClose={onClose} width={700}>
      <div className="space-y-3">
        <ul className="space-y-1">
          {providers.length === 0 ? (
            <li className="text-[11px] text-[var(--text-tertiary)]">
              {t('No media provider yet. A provider is independent of the chat profile: the local engine can stay text-only while images come from ComfyUI on another machine.')}
            </li>
          ) : null}
          {providers.map((provider) => {
            const report = reports[provider.id]
            return (
              <li
                key={provider.id}
                className={`rounded-[var(--radius-sm)] border px-2 py-1.5 ${
                  form.id === provider.id
                    ? 'border-[var(--border-strong)] bg-[var(--bg-elevated)]'
                    : 'border-transparent hover:bg-[var(--bg-hover)]'
                }`}
              >
                <div className="flex items-center gap-2">
                  <button type="button" className="min-w-0 flex-1 text-left" onClick={() => setForm(edit(provider))}>
                    <span className="flex flex-wrap items-center gap-1.5">
                      <span className="truncate text-[12px]">{provider.name}</span>
                      <Badge tone="neutral">{provider.adapter}</Badge>
                      <Badge tone="neutral">{provider.capability}</Badge>
                      {provider.is_default_image ? <Badge tone="accent">{t('img default')}</Badge> : null}
                      {provider.is_default_video ? <Badge tone="accent">{t('video default')}</Badge> : null}
                      {!provider.enabled ? <Badge tone="error">{t('off')}</Badge> : null}
                      {provider.has_key ? <Badge tone="approx">{t('key')}</Badge> : null}
                    </span>
                    <span className="block truncate font-mono text-[10px] text-[var(--text-tertiary)]">
                      {provider.base_url || provider.binary_path || t('no endpoint configured')}
                    </span>
                  </button>
                  <Button variant="ghost" disabled={busy} onClick={() => void test(provider.id)}>
                    {t('Test')}
                  </Button>
                  <Button
                    variant="ghost"
                    onClick={() => void removeProvider(provider.id)}
                    title={t('Delete provider')}
                  >
                    {t('Delete')}
                  </Button>
                </div>
                {report ? (
                  <p className="mt-1 flex items-center gap-2 text-[10px]">
                    <Badge tone={report.ok ? 'exact' : 'error'}>{report.ok ? t('ok') : t('failed')}</Badge>
                    <span className="tnum text-[var(--text-secondary)]">{report.latency_ms} ms</span>
                    <span className="truncate text-[var(--text-tertiary)]">
                      {report.ok ? report.detail : report.error}
                    </span>
                  </p>
                ) : null}
              </li>
            )
          })}
        </ul>

        <MediaForm
          form={form}
          setForm={setForm}
          busy={busy}
          onSave={() => void save()}
          onReset={() => setForm(EMPTY_MEDIA_FORM)}
        />

        {activeSessionId ? <QuickGenerate /> : null}

        {error ? <p className="text-[11px] text-[var(--error-text)]">{error}</p> : null}
      </div>
    </Modal>
  )
}
