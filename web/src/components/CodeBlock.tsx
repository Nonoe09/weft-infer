import { Check, Copy, ExternalLink, WrapText } from 'lucide-react'
import { useState, type ReactNode } from 'react'

import { ui } from '../stores/ui'
import { useI18n } from '../i18n'
import { copyText } from '../lib/clipboard'
import { highlight, languageLabel } from '../lib/highlight'

export function CopyButton({ text, label }: { text: string; label?: string }) {
  const { t } = useI18n()
  const [copied, setCopied] = useState(false)
  const copy = async (): Promise<void> => {
    if (!(await copyText(text))) {
      ui.toast('Copy failed — select the text manually', 'error')
      return
    }
    setCopied(true)
    window.setTimeout(() => setCopied(false), 1200)
  }
  return (
    <button
      type="button"
      onClick={() => void copy()}
      className={`code-btn${copied ? ' copied' : ''}`}
      title={copied ? t('Copied') : t('Copy code')}
      aria-label={label ?? (copied ? t('Copied') : t('Copy code'))}
    >
      {copied ? <Check size={11} strokeWidth={1.5} /> : <Copy size={11} strokeWidth={1.5} />}
      {label ?? (copied ? t('Copied') : t('Copy'))}
    </button>
  )
}

export function CodeBlock({
  language,
  code,
  previewable = false,
  children,
}: {
  language: string
  code: string
  previewable?: boolean
  children?: ReactNode
}) {
  const { t } = useI18n()
  const [wrap, setWrap] = useState(false)
  const raw = language.trim().toLowerCase()
  const canPreview = previewable && (raw === 'html' || raw === 'svg')
  return (
    <div className={`code-block${wrap ? ' is-wrap' : ''}`} data-code-lang={raw}>
      <div className="code-head">
        <span className="code-lang">{languageLabel(language)}</span>
        <span className="code-actions">
          {canPreview ? (
            <button
              type="button"
              onClick={() => ui.openPreview({ language: raw, source: code })}
              title={t('Preview')}
              aria-label={t('Preview')}
              className="code-btn"
            >
              <ExternalLink size={11} strokeWidth={1.5} />
              {t('Preview')}
            </button>
          ) : null}
          <button
            type="button"
            onClick={() => setWrap((value) => !value)}
            aria-pressed={wrap}
            className="code-btn"
            title={t('Wrap')}
          >
            <WrapText size={11} strokeWidth={1.5} />
            {t('Wrap')}
          </button>
          <CopyButton text={code} />
        </span>
      </div>
      <pre className="code-pre">
        <code className="hljs" dangerouslySetInnerHTML={{ __html: highlight(code, language) }} />
      </pre>
      {children}
    </div>
  )
}
