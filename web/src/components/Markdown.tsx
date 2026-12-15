import { useMemo, type MouseEvent } from 'react'

import { desktop } from '../api/desktop'
import { useI18n } from '../i18n'
import { copyText } from '../lib/clipboard'
import { renderMarkdown } from '../lib/markdown'
import { ui } from '../stores/ui'

/** Markdown -> sanitised HTML with math, highlighted code blocks and delegated controls. */
export function Markdown({ text, streaming = false }: { text: string; streaming?: boolean }) {
  const { t, locale } = useI18n()
  const html = useMemo(() => renderMarkdown(text, t, streaming), [text, t, locale, streaming])

  const onClick = (event: MouseEvent<HTMLDivElement>): void => {
    const target = event.target
    if (!(target instanceof Element)) return
    const button = target.closest<HTMLButtonElement>('[data-code-action]')
    if (button) {
      const block = button.closest<HTMLElement>('.code-block')
      if (!block) return
      const code = block.querySelector('code')?.textContent ?? ''
      const action = button.dataset.codeAction
      if (action === 'copy') {
        void copyText(code).then((ok) => {
          if (!ok) return
          button.classList.add('copied')
          window.setTimeout(() => button.classList.remove('copied'), 1300)
        })
      } else if (action === 'wrap') {
        const next = !block.classList.contains('is-wrap')
        block.classList.toggle('is-wrap', next)
        button.setAttribute('aria-pressed', next ? 'true' : 'false')
      } else if (action === 'preview') {
        ui.openPreview({ language: block.dataset.codeLang ?? '', source: code })
      }
      return
    }
    const anchor = target.closest<HTMLAnchorElement>('a[href]')
    if (!anchor) return
    const href = anchor.getAttribute('href') ?? ''
    if (/^https?:\/\//i.test(href)) {
      event.preventDefault()
      void desktop.openExternal(href).catch(() => {})
    }
  }

  return (
    <div
      className={`md${streaming ? ' md-streaming' : ''}`}
      onClick={onClick}
      dangerouslySetInnerHTML={{ __html: html }}
    />
  )
}
