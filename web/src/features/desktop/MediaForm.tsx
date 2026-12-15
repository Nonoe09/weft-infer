// Media provider form, extracted from the dialog so both files stay small.
// A preset fills the fields that differ between ecosystems; everything else is editable.

import type { Dispatch, SetStateAction } from 'react'

import type { MediaAdapter, MediaCapability } from '../../api/desktop'
import { Badge, Button, Field, Select, TextInput } from '../../components/controls'
import { useI18n, type MessageKey } from '../../i18n'
import { PRESETS } from './mediaPresets'

export interface MediaFormState {
  id?: string
  name: string
  adapter: MediaAdapter
  capability: MediaCapability
  base_url: string
  api_key: string
  model: string
  workflow_json: string
  binary_path: string
  extra_json: string
  enabled: boolean
  is_default_image: boolean
  is_default_video: boolean
}

export const EMPTY_MEDIA_FORM: MediaFormState = {
  name: '',
  adapter: 'openai_images',
  capability: 'image',
  base_url: '',
  api_key: '',
  model: '',
  workflow_json: '',
  binary_path: '',
  extra_json: '{}',
  enabled: true,
  is_default_image: true,
  is_default_video: false,
}

function adapterLabel(adapter: MediaAdapter, t: (key: MessageKey) => string): string {
  if (adapter === 'openai_images') return t('OpenAI Images')
  if (adapter === 'comfyui') return t('ComfyUI')
  if (adapter === 'async_video_http') return t('Async Video')
  return t('Local sd.cpp')
}

const area =
  'scroll-y w-full resize-none rounded-[var(--radius-sm)] border border-[var(--border-subtle)] bg-[var(--bg-elevated)] px-2 py-1 font-mono text-[11px] outline-none focus:border-[var(--border-strong)]'

export function MediaForm({
  form,
  setForm,
  busy,
  onSave,
  onReset,
}: {
  form: MediaFormState
  setForm: Dispatch<SetStateAction<MediaFormState>>
  busy: boolean
  onSave: () => void
  onReset: () => void
}) {
  const { t } = useI18n()
  const patch = (update: Partial<MediaFormState>): void => setForm((current) => ({ ...current, ...update }))
  const needsWorkflow = form.adapter === 'comfyui'
  const needsBinary = form.adapter === 'local_sd_cli'
  return (
    <div className="space-y-2 rounded-[var(--radius-sm)] border border-[var(--border-subtle)] p-2">
      <div className="flex flex-wrap items-center gap-1">
        {PRESETS.map((preset) => (
          <Button
            key={preset.id}
            variant="ghost"
            title={t(preset.hint as MessageKey)}
            onClick={() => patch(preset.patch)}
          >
            {t(preset.label as MessageKey)}
          </Button>
        ))}
        <span className="ml-auto text-[10px] text-[var(--text-tertiary)]">
          {form.id ? t('editing an existing provider') : t('new provider')}
        </span>
      </div>

      <div className="grid grid-cols-2 gap-2">
        <Field label={t('Name')}>
          <TextInput
            value={form.name}
            placeholder="FLUX on 102"
            onChange={(event) => patch({ name: event.target.value })}
          />
        </Field>
        <Field label={t('Adapter')}>
          <Select
            value={form.adapter}
            onChange={(event) => patch({ adapter: event.target.value as MediaAdapter })}
          >
            <option value="openai_images">{t('OpenAI Images')}</option>
            <option value="comfyui">{t('ComfyUI')}</option>
            <option value="async_video_http">{t('Async Video')}</option>
            <option value="local_sd_cli">{t('Local sd.cpp')}</option>
          </Select>
        </Field>
      </div>

      <div className="grid grid-cols-2 gap-2">
        <Field label={t('Base URL')} hint={needsBinary ? t('not used by the CLI adapter') : undefined}>
          <TextInput
            value={form.base_url}
            placeholder="http://127.0.0.1:8188"
            disabled={needsBinary}
            onChange={(event) => patch({ base_url: event.target.value })}
          />
        </Field>
        <Field label={t('Model')} hint={t('ComfyUI: checkpoint name. OpenAI: model id')}>
          <TextInput
            value={form.model}
            placeholder={needsWorkflow ? 'flux1-dev.safetensors' : 'gpt-image-1'}
            onChange={(event) => patch({ model: event.target.value })}
          />
        </Field>
      </div>

      {needsBinary ? (
        <Field label={t('Binary path')} hint={t('`sd` on PATH, or an absolute path')}>
          <TextInput
            value={form.binary_path}
            placeholder="/usr/local/bin/sd"
            onChange={(event) => patch({ binary_path: event.target.value })}
          />
        </Field>
      ) : null}

      <Field
        label={t('API key')}
        hint={form.id ? t('leave blank to keep the stored key') : t('stored in SQLite, never sent back to this window')}
      >
        <TextInput
          type="password"
          value={form.api_key}
          placeholder={form.id ? t('•••••• (unchanged)') : 'sk-…'}
          onChange={(event) => patch({ api_key: event.target.value })}
        />
      </Field>

      <Field label={t('Capability')}>
        <Select
          value={form.capability}
          onChange={(event) => patch({ capability: event.target.value as MediaCapability })}
        >
          <option value="image">{t('image')}</option>
          <option value="video">{t('video')}</option>
          <option value="both">{t('both')}</option>
        </Select>
      </Field>

      {needsWorkflow ? (
        <Field label={t('Workflow JSON')} hint={t('Placeholders: prompt, negative_prompt, width, height, seed, frames')}>
          <textarea
            rows={5}
            value={form.workflow_json}
            placeholder={t('{} — empty uses the built-in text-to-image graph')}
            onChange={(event) => patch({ workflow_json: event.target.value })}
            className={area}
          />
        </Field>
      ) : null}

      <Field label={t('Extra JSON')} hint={t('async video endpoints, sd.cpp model_path, timeout')}>
        <textarea
          rows={4}
          value={form.extra_json}
          onChange={(event) => patch({ extra_json: event.target.value })}
          className={area}
        />
      </Field>

      <div className="flex flex-wrap items-center gap-3 text-[11px] text-[var(--text-secondary)]">
        <label className="flex items-center gap-1">
          <input
            type="checkbox"
            checked={form.enabled}
            onChange={(event) => patch({ enabled: event.target.checked })}
            className="accent-[var(--chart-1)]"
          />
          {t('Enabled')}
        </label>
        <label className="flex items-center gap-1">
          <input
            type="checkbox"
            checked={form.is_default_image}
            onChange={(event) => patch({ is_default_image: event.target.checked })}
            className="accent-[var(--chart-1)]"
          />
          {t('default for images')}
        </label>
        <label className="flex items-center gap-1">
          <input
            type="checkbox"
            checked={form.is_default_video}
            onChange={(event) => patch({ is_default_video: event.target.checked })}
            className="accent-[var(--chart-1)]"
          />
          {t('default for video')}
        </label>
        <Badge tone={form.adapter === 'comfyui' ? 'accent' : 'neutral'}>{adapterLabel(form.adapter, t)}</Badge>
      </div>

      <div className="flex justify-end gap-2">
        <Button variant="ghost" onClick={onReset}>
          {t('Reset')}
        </Button>
        <Button variant="primary" disabled={busy || form.name.trim().length === 0} onClick={onSave}>
          {form.id ? t('Save changes') : t('Add provider')}
        </Button>
      </div>
    </div>
  )
}
