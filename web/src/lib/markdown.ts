// Safe offline Markdown pipeline: math extraction before marked, raw HTML escaped,
// DOMPurify sanitisation, GFM table wrapping, trusted MathML insertion, code blocks
// with highlight.js + wrap/copy controls. Nothing throws on partial streaming input.

import DOMPurify from 'dompurify'
import katex from 'katex'
import { Marked, type Token, type Tokens } from 'marked'

import type { MessageKey } from '../i18n/keys'
import { escapeHtml, highlight, languageLabel } from './highlight'

export type Translate = (key: MessageKey, vars?: Record<string, string | number>) => string

interface MathItem {
  tex: string
  display: boolean
}

interface RendererThis {
  parser: { parseInline(tokens: Token[]): string }
}

function findClosingDoubleDollar(text: string, from: number): number {
  let cursor = from
  while (cursor < text.length - 1) {
    if (text[cursor] === '\\') {
      cursor += 2
      continue
    }
    if (text[cursor] === '$' && text[cursor + 1] === '$') return cursor
    cursor += 1
  }
  return -1
}

/** Remove math regions outside code fences/inline code and replace with safe tokens. */
export function extractMath(source: string): { text: string; items: MathItem[] } {
  const items: MathItem[] = []
  let out = ''
  let i = 0
  const inline = (tex: string): string => {
    const id = items.length
    items.push({ tex: tex.trim(), display: false })
    return `WEFTMATHI${id}X`
  }
  const block = (tex: string): string => {
    const id = items.length
    items.push({ tex: tex.trim(), display: true })
    return `\n\nWEFTMATHB${id}X\n\n`
  }
  while (i < source.length) {
    const ch = source[i]!
    if (ch === '\\' && source[i + 1] === '$') {
      out += '\\$'
      i += 2
      continue
    }
    if ((i === 0 || source[i - 1] === '\n') && (source.startsWith('```', i) || source.startsWith('~~~', i))) {
      const marker = source[i]!
      let run = 0
      while (source[i + run] === marker) run += 1
      let lineEnd = source.indexOf('\n', i)
      lineEnd = lineEnd < 0 ? source.length : lineEnd + 1
      out += source.slice(i, lineEnd)
      i = lineEnd
      while (i < source.length) {
        let next = source.indexOf('\n', i)
        next = next < 0 ? source.length : next + 1
        const line = source.slice(i, next)
        out += line
        i = next
        const trimmed = line.trim()
        if (trimmed.length >= run && trimmed.startsWith(marker.repeat(run)) &&
            trimmed.replace(new RegExp(`^\\${marker}+$`), '').length === 0) break
        if (next >= source.length) break
      }
      continue
    }
    if (ch === '`') {
      let run = 0
      while (source[i + run] === '`') run += 1
      const close = source.indexOf('`'.repeat(run), i + run)
      if (close >= 0) {
        out += source.slice(i, close + run)
        i = close + run
      } else {
        out += source.slice(i)
        i = source.length
      }
      continue
    }
    if (source.startsWith('$$', i)) {
      const close = findClosingDoubleDollar(source, i + 2)
      if (close >= 0) {
        const tex = source.slice(i + 2, close)
        if (tex.trim()) {
          out += block(tex)
          i = close + 2
          continue
        }
      }
      out += '$$'
      i += 2
      continue
    }
    if (source.startsWith('\\[', i)) {
      const close = source.indexOf('\\]', i + 2)
      if (close >= 0) {
        out += block(source.slice(i + 2, close))
        i = close + 2
        continue
      }
      out += '\\['
      i += 2
      continue
    }
    if (source.startsWith('\\(', i)) {
      const close = source.indexOf('\\)', i + 2)
      if (close >= 0) {
        out += inline(source.slice(i + 2, close))
        i = close + 2
        continue
      }
      out += '\\('
      i += 2
      continue
    }
    if (ch === '$' && i + 1 < source.length && !/\s/.test(source[i + 1]!) && source[i + 1] !== '$') {
      let j = i + 1
      let close = -1
      while (j < source.length) {
        if (source[j] === '\\') {
          j += 2
          continue
        }
        if (source[j] === '\n') break
        if (source[j] === '$') {
          if (j > i + 1 && !/\s/.test(source[j - 1]!) && source[j + 1] !== '$') close = j
          break
        }
        j += 1
      }
      if (close > 0) {
        out += inline(source.slice(i + 1, close))
        i = close + 1
        continue
      }
    }
    out += ch
    i += 1
  }
  return { text: out, items }
}

function safeHref(href: string, image = false): string {
  const value = href.trim()
  if (!value) return ''
  const lower = value.toLowerCase()
  if (lower.startsWith('javascript:') || lower.startsWith('vbscript:')) return ''
  if (lower.startsWith('data:')) {
    return image && /^data:image\/(png|jpeg|gif|webp);base64,/i.test(value) ? value : ''
  }
  if (lower.startsWith('http://') || lower.startsWith('https://') || lower.startsWith('mailto:') ||
      lower.startsWith('#') || value.startsWith('/') || value.startsWith('./') ||
      value.startsWith('../')) return value
  if (/^[a-zA-Z][a-zA-Z0-9+.-]*:/.test(value)) return ''
  return value
}

function renderMath(tex: string, display: boolean): string {
  try {
    const html = katex.renderToString(tex, {
      displayMode: display,
      output: 'mathml',
      throwOnError: false,
      strict: 'ignore',
      trust: false,
    })
    return `<span class="${display ? 'math-block' : 'math-inline'}" data-math="${display ? 'block' : 'inline'}">${html}</span>`
  } catch {
    const raw = escapeHtml(display ? `$$${tex}$$` : `$${tex}$`)
    return `<code class="math-fallback">${raw}</code>`
  }
}

function codeBlockHtml(code: string, language: string, t: Translate): string {
  const raw = language.trim().toLowerCase().replace(/^language-/, '')
  const label = languageLabel(language)
  const body = highlight(code, language)
  const previewable = raw === 'html' || raw === 'svg'
  const preview = previewable
    ? `<button type="button" class="code-btn" data-code-action="preview" title="${escapeHtml(t('Preview'))}" aria-label="${escapeHtml(t('Preview'))}">${escapeHtml(t('Preview'))}</button>`
    : ''
  return (
    `<div class="code-block" data-code-lang="${escapeHtml(raw)}">` +
    `<div class="code-head"><span class="code-lang">${escapeHtml(label)}</span>` +
    `<span class="code-actions">${preview}` +
    `<button type="button" class="code-btn" data-code-action="wrap" aria-pressed="false" title="${escapeHtml(t('Wrap'))}">${escapeHtml(t('Wrap'))}</button>` +
    `<button type="button" class="code-btn code-copy" data-code-action="copy" title="${escapeHtml(t('Copy code'))}">` +
    `<span class="code-btn-idle">${escapeHtml(t('Copy'))}</span><span class="code-btn-done">${escapeHtml(t('Copied'))}</span>` +
    `</button></span></div>` +
    `<pre class="code-pre"><code class="hljs">${body}</code></pre></div>`
  )
}

function createMarkdown(t: Translate): Marked {
  return new Marked({
    gfm: true,
    breaks: false,
    pedantic: false,
    renderer: {
      html(token: Tokens.HTML | Tokens.Tag): string {
        return escapeHtml(token.text)
      },
      code(token: Tokens.Code): string {
        return codeBlockHtml(token.text, token.lang ?? '', t)
      },
      link(this: RendererThis, token: Tokens.Link): string {
        const href = safeHref(token.href)
        const content = this.parser.parseInline(token.tokens)
        if (!href) return content
        const title = token.title ? ` title="${escapeHtml(token.title)}"` : ''
        return `<a href="${escapeHtml(href)}"${title} target="_blank" rel="noopener noreferrer">${content}</a>`
      },
      image(token: Tokens.Image): string {
        const src = safeHref(token.href, true)
        if (!src) return escapeHtml(token.text)
        const title = token.title ? ` title="${escapeHtml(token.title)}"` : ''
        return `<img src="${escapeHtml(src)}" alt="${escapeHtml(token.text)}"${title} loading="lazy">`
      },
    },
  })
}

function alignTableCells(html: string): string {
  return html.replace(/<(td|th)([^>]*)>([\s\S]*?)<\/\1>/g, (whole, tag: string, attrs: string, inner: string) => {
    const text = inner.replace(/<[^>]+>/g, '').trim()
    const numeric = /^[+-]?(?:\d[\d,]*(?:\.\d+)?|\.\d+)(?:%|×|x)?$/.test(text)
    if (!numeric || /align=/.test(attrs)) return whole
    const extra = /class=/.test(attrs) ? '' : ' class="num"'
    return `<${tag}${attrs}${extra}>${inner}</${tag}>`
  })
}

function appendStreamCaret(html: string): string {
  const caret = '<span class="stream-caret" aria-hidden="true"></span>'
  const candidates = ['</p>', '</li>', '</h1>', '</h2>', '</h3>', '</h4>']
  let best = -1
  for (const closing of candidates) best = Math.max(best, html.lastIndexOf(closing))
  if (best >= 0) return `${html.slice(0, best)}${caret}${html.slice(best)}`
  return `${html}${caret}`
}

export function renderMarkdown(source: string, t: Translate, streaming = false): string {
  const { text, items } = extractMath(source)
  const marked = createMarkdown(t)
  let html = marked.parse(text, { async: false }) as string
  html = DOMPurify.sanitize(html, {
    ADD_ATTR: ['target', 'rel', 'align', 'aria-pressed', 'aria-label', 'role', 'title'],
    ADD_TAGS: ['button', 'span', 'div'],
    FORBID_TAGS: ['script', 'iframe', 'object', 'embed', 'form', 'style', 'link', 'meta', 'base'],
    FORBID_ATTR: ['style'],
    ALLOW_DATA_ATTR: true,
    ALLOW_ARIA_ATTR: true,
  })
  html = html
    .replace(/<table>/g, '<div class="table-wrap"><table>')
    .replace(/<\/table>/g, '</table></div>')
  html = alignTableCells(html)
  for (let index = 0; index < items.length; index += 1) {
    const item = items[index]!
    const token = item.display ? `WEFTMATHB${index}X` : `WEFTMATHI${index}X`
    const rendered = renderMath(item.tex, item.display)
    if (item.display) {
      const wrapped = `<p>${token}</p>`
      if (html.includes(wrapped)) html = html.replace(wrapped, () => rendered)
      else html = html.split(token).join(rendered)
    } else {
      html = html.split(token).join(rendered)
    }
  }
  if (streaming) html = appendStreamCaret(html)
  return html
}
