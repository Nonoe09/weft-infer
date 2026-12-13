import { Eye, EyeOff } from 'lucide-react'

import type { ClusterPolicy, ClusterWireCodec, LocalModel } from '../../api/types'
import { Field, Select, TextInput } from '../../components/controls'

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
  return (
    <div className="grid grid-cols-1 gap-2 sm:grid-cols-2">
      <Field label="local model" hint="this head">
        <Select value={draft.model} onChange={(e) => set('model', e.target.value)}>
          {models.length === 0 ? <option value="">no local models</option> : null}
          {models.map((m) => (
            <option key={m.id} value={m.id}>
              {m.id} · {m.quant || 'fp16'}
            </option>
          ))}
        </Select>
      </Field>
      <Field label="policy">
        <Select
          value={draft.policy}
          onChange={(e) => set('policy', e.target.value as ClusterPolicy)}
        >
          <option value="balanced">balanced</option>
          <option value="capacity">capacity</option>
        </Select>
      </Field>
      <Field label="peer host">
        <TextInput
          value={draft.peerHost}
          placeholder="192.168.1.102"
          spellCheck={false}
          onChange={(e) => set('peerHost', e.target.value)}
        />
      </Field>
      <Field label="peer port">
        <TextInput
          value={draft.peerPort}
          inputMode="numeric"
          className="tnum"
          onChange={(e) => set('peerPort', e.target.value)}
        />
      </Field>
      <Field label="psk" hint="min 8 bytes">
        <div className="relative">
          <TextInput
            type={visible ? 'text' : 'password'}
            value={draft.psk}
            spellCheck={false}
            autoComplete="off"
            placeholder="shared secret"
            className="pr-8 font-mono"
            onChange={(e) => set('psk', e.target.value)}
          />
          <button
            type="button"
            aria-label={visible ? 'Hide psk' : 'Show psk'}
            title={visible ? 'Hide psk' : 'Show psk'}
            onClick={toggleVisible}
            className="absolute right-1 top-1 grid h-5 w-6 place-items-center rounded-[4px] text-[var(--text-tertiary)] hover:bg-[var(--bg-hover)] hover:text-[var(--text-primary)]"
          >
            {visible ? (
              <EyeOff size={13} strokeWidth={1.5} />
            ) : (
              <Eye size={13} strokeWidth={1.5} />
            )}
          </button>
        </div>
      </Field>
      <Field label="wire codec">
        <Select
          value={draft.codec}
          onChange={(e) => set('codec', e.target.value as ClusterWireCodec)}
        >
          <option value="auto">auto</option>
          <option value="fp16">fp16</option>
          <option value="int8">int8</option>
        </Select>
      </Field>
      <Field label="split">
        <div className="flex gap-1">
          <Select
            value={draft.splitMode}
            onChange={(e) => set('splitMode', e.target.value as Draft['splitMode'])}
          >
            <option value="auto">auto</option>
            <option value="manual">layers</option>
          </Select>
          {draft.splitMode === 'manual' ? (
            <TextInput
              value={draft.splitLayers}
              inputMode="numeric"
              placeholder="24"
              className="tnum w-20"
              onChange={(e) => set('splitLayers', e.target.value)}
            />
          ) : null}
        </div>
      </Field>
      <Field label="local vram budget" hint="MiB, optional">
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
