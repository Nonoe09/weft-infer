import { Eye, EyeOff } from 'lucide-react'

import type { ClusterPolicy, ClusterWireCodec, LocalModel } from '../../api/types'
import { Field, Select, TextInput } from '../../components/controls'
import { useI18n } from '../../i18n'

export interface Draft {
  model: string
  peerHost: string
  peerPort: string
  psk: string
  splitMode: 'auto' | 'manual'
  splitLayers: string
  policy: ClusterPolicy
  codec: ClusterWireCodec
  vramBudget: string
}

export interface PairingFieldsProps {
  draft: Draft
  models: LocalModel[]
  visible: boolean
  set: <K extends keyof Draft>(key: K, value: Draft[K]) => void
  toggleVisible: () => void
}

/** The pairing form body. All values are the exact fields `POST /v1/cluster/connect` reads. */
export function PairingFields({ draft, models, visible, set, toggleVisible }: PairingFieldsProps) {
  const { t } = useI18n()
  return (
    <div className="loom-field-grid">
      <Field label={t('local model')} hint={t('this head')}>
        <Select value={draft.model} onChange={(e) => set('model', e.target.value)}>
          {models.length === 0 ? <option value="">{t('no local models')}</option> : null}
          {models.map((m) => (
            <option key={m.id} value={m.id}>
              {m.id} · {m.quant || 'fp16'}
            </option>
          ))}
        </Select>
      </Field>
      <Field label={t('policy')}>
        <Select
          value={draft.policy}
          onChange={(e) => set('policy', e.target.value as ClusterPolicy)}
        >
          <option value="balanced">{t('balanced')}</option>
          <option value="capacity">{t('capacity')}</option>
        </Select>
      </Field>
      <Field label={t('peer host')}>
        <TextInput
          value={draft.peerHost}
          placeholder="192.168.1.102"
          spellCheck={false}
          onChange={(e) => set('peerHost', e.target.value)}
        />
      </Field>
      <Field label={t('peer port')}>
        <TextInput
          value={draft.peerPort}
          inputMode="numeric"
          className="tnum"
          onChange={(e) => set('peerPort', e.target.value)}
        />
      </Field>
      <Field label={t('psk')} hint={t('min 8 bytes')}>
        <div className="relative min-w-0">
          <TextInput
            type={visible ? 'text' : 'password'}
            value={draft.psk}
            spellCheck={false}
            autoComplete="off"
            placeholder={t('shared secret')}
            className="pr-9 font-mono"
            onChange={(e) => set('psk', e.target.value)}
          />
          <button
            type="button"
            aria-label={visible ? t('Hide psk') : t('Show psk')}
            title={visible ? t('Hide psk') : t('Show psk')}
            onClick={toggleVisible}
            className="absolute top-1 right-1 grid h-6 w-7 place-items-center rounded-full text-[var(--text-tertiary)] hover:bg-[var(--bg-hover)] hover:text-[var(--text-primary)]"
          >
            {visible ? (
              <EyeOff size={13} strokeWidth={1.5} />
            ) : (
              <Eye size={13} strokeWidth={1.5} />
            )}
          </button>
        </div>
      </Field>
      <Field label={t('wire codec')}>
        <Select
          value={draft.codec}
          onChange={(e) => set('codec', e.target.value as ClusterWireCodec)}
        >
          <option value="auto">{t('auto')}</option>
          <option value="fp16">fp16</option>
          <option value="int8">int8</option>
        </Select>
      </Field>
      <Field label={t('split')}>
        <div className="flex min-w-0 gap-1.5">
          <Select
            value={draft.splitMode}
            onChange={(e) => set('splitMode', e.target.value as Draft['splitMode'])}
          >
            <option value="auto">{t('auto')}</option>
            <option value="manual">{t('layers')}</option>
          </Select>
          {draft.splitMode === 'manual' ? (
            <TextInput
              value={draft.splitLayers}
              inputMode="numeric"
              placeholder="24"
              className="tnum w-20 flex-none"
              onChange={(e) => set('splitLayers', e.target.value)}
            />
          ) : null}
        </div>
      </Field>
      <Field label={t('local vram budget')} hint={t('MiB, optional')}>
        <TextInput
          value={draft.vramBudget}
          inputMode="numeric"
          placeholder="0"
          className="tnum"
          onChange={(e) => set('vramBudget', e.target.value)}
        />
      </Field>
    </div>
  )
}
