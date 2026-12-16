import { Eye, EyeOff, ShieldCheck } from 'lucide-react'
import { useEffect, useState } from 'react'

import { isImeComposing } from '../../lib/ime'

import { Badge, Button, Field, TextInput } from '../../components/controls'
import { Modal } from '../../components/Modal'
import { useI18n } from '../../i18n'
import { useStore } from '../../stores/createStore'
import {
  authStore,
  clearKey,
  closeAuth,
  currentKey,
  saveKey,
} from '../../stores/auth'

export function AuthModal() {
  const { t } = useI18n()
  const { open, required, hasKey, checking, rejected, error } = useStore(authStore)
  const [draft, setDraft] = useState('')
  const [visible, setVisible] = useState(false)

  useEffect(() => {
    if (!open) return
    setDraft(currentKey())
    setVisible(false)
  }, [open])

  const submit = (): void => {
    void saveKey(draft)
  }

  return (
    <Modal
      open={open}
      title={t('API key')}
      width={460}
      onClose={closeAuth}
      footer={
        <>
          <Button variant="ghost" disabled={!hasKey} onClick={clearKey}>
            {t('Clear stored key')}
          </Button>
          <Button variant="ghost" onClick={closeAuth}>
            {required && !hasKey ? t('Later') : t('Cancel')}
          </Button>
          <Button variant="primary" disabled={checking} onClick={submit}>
            {checking ? t('Verifying…') : t('Save & verify')}
          </Button>
        </>
      }
    >
      <div className="flex items-start gap-2">
        <ShieldCheck
          size={15}
          strokeWidth={1.5}
          className={required ? 'mt-[2px] text-[var(--approx)]' : 'mt-[2px] text-[var(--exact)]'}
        />
        <div className="min-w-0 flex-1">
          <p className="text-[12px] leading-relaxed text-[var(--text-secondary)]">
            {required
              ? t('This server enforces an API key on every /v1/* route. The console sends it as Authorization: Bearer.')
              : t('This server does not require a key. You can still store one for a server that does.')}
          </p>
          <div className="mt-1 flex items-center gap-2">
            <Badge tone={required ? 'approx' : 'neutral'}>
              {required ? t('auth required') : t('auth optional')}
            </Badge>
            <Badge tone={hasKey ? 'exact' : 'neutral'}>{hasKey ? t('key stored') : t('no key')}</Badge>
            {rejected ? <Badge tone="error">401</Badge> : null}
          </div>
        </div>
      </div>

      <div className="mt-3">
        <Field label={t('API key')} hint={t('stored in this browser only')}>
          <div className="relative">
            <TextInput
              type={visible ? 'text' : 'password'}
              value={draft}
              autoFocus
              spellCheck={false}
              autoComplete="off"
              placeholder="<YOUR_API_KEY>"
              className="pr-8 font-mono"
              onChange={(event) => setDraft(event.target.value)}
              onKeyDown={(event) => {
                if (isImeComposing(event)) return
                if (event.key === 'Enter') submit()
              }}
            />
            <button
              type="button"
              aria-label={visible ? t('Hide key') : t('Show key')}
              title={visible ? t('Hide key') : t('Show key')}
              onClick={() => setVisible((v) => !v)}
              className="absolute right-1 top-1 grid h-5 w-6 place-items-center rounded-[4px] text-[var(--text-tertiary)] hover:bg-[var(--bg-hover)] hover:text-[var(--text-primary)]"
            >
              {visible ? <EyeOff size={13} strokeWidth={1.5} /> : <Eye size={13} strokeWidth={1.5} />}
            </button>
          </div>
        </Field>
      </div>

      {error ? (
        <p
          role="alert"
          className="mt-2 rounded-[var(--radius-sm)] border border-[var(--error)] bg-[var(--badge-error-bg)] px-2 py-1.5 text-[11px] break-words text-[var(--error-text)]"
        >
          {error}
        </p>
      ) : null}

      <p className="mt-2 text-[10px] leading-relaxed text-[var(--text-tertiary)]">
        {t('Saving verifies the key with a real GET /v1/system/telemetry. Only a 200 stores it and resumes the 1 s telemetry poll; a 401 keeps this dialog open.')}
      </p>
    </Modal>
  )
}
