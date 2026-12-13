import DOMPurify from 'dompurify'
import { marked } from 'marked'
import { useMemo } from 'react'

import { CodeBlock } from './CodeBlock'

interface MarkdownToken {
  type: string
  raw: string
  lang?: string
  text?: string
  tokens?: MarkdownToken[]
}

/** Markdown -> sanitised HTML, with fenced code blocks rendered by CodeBlock. */
export function Markdown({ text }: { text: string }) {
  const nodes = useMemo(() => {
    const tokens = marked.lexer(text) as unknown as MarkdownToken[]
    return tokens.map((token, index) => {
      if (token.type === 'code') {
        return (
          <CodeBlock
            key={index}
            language={token.lang ?? ''}
            code={token.text ?? ''}
            previewable={token.lang === 'html' || token.lang === 'svg'}
          />
        )
      }
      const html = marked.parser([token] as never) as string
      const clean = DOMPurify.sanitize(html, {
        ADD_ATTR: ['target', 'rel'],
        FORBID_TAGS: ['script', 'iframe', 'object', 'embed', 'form'],
      })
      return <div key={index} className="md" dangerouslySetInnerHTML={{ __html: clean }} />
    })
  }, [text])

  return <div className="md">{nodes}</div>
}
