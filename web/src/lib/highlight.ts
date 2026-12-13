// Very small, allocation-conscious syntax highlighter. It exists so code blocks do not
// look like a wall of grey; it is not a parser and never claims to be one. Input is
// HTML-escaped as we scan, so the output is safe to inject.

const KEYWORDS = new Set([
  'const', 'let', 'var', 'function', 'return', 'if', 'else', 'for', 'while', 'class',
  'import', 'from', 'export', 'default', 'async', 'await', 'try', 'catch', 'throw',
  'new', 'typeof', 'interface', 'type', 'extends', 'implements', 'public', 'private',
  'def', 'elif', 'lambda', 'yield', 'with', 'as', 'in', 'is', 'not', 'and', 'or',
  'fn', 'pub', 'mut', 'impl', 'struct', 'enum', 'match', 'use', 'mod', 'crate',
  'true', 'false', 'null', 'None', 'True', 'False',
])

const COMMENT_PREFIX: Record<string, string[]> = {
  python: ['#'],
  py: ['#'],
  bash: ['#'],
  sh: ['#'],
  shell: ['#'],
  yaml: ['#'],
  toml: ['#'],
  json: [],
}

function esc(ch: string): string {
  if (ch === '&') return '&amp;'
  if (ch === '<') return '&lt;'
  if (ch === '>') return '&gt;'
  return ch
}

function span(kind: string, text: string): string {
  return `<span class="hl-${kind}">${text}</span>`
}

/** Returns HTML with `hl-*` spans; callers must render it as innerHTML. */
export function highlight(code: string, language: string): string {
  const lang = language.toLowerCase()
  const lineComments = COMMENT_PREFIX[lang] ?? ['//']
  let out = ''
  let i = 0
  while (i < code.length) {
    const ch = code[i]!
    const rest = code.slice(i)

    const prefix = lineComments.find((p) => rest.startsWith(p))
    if (prefix) {
      const end = code.indexOf('\n', i)
      const stop = end < 0 ? code.length : end
      out += span('comment', esc(code.slice(i, stop)))
      i = stop
      continue
    }
    if (rest.startsWith('/*')) {
      const end = code.indexOf('*/', i + 2)
      const stop = end < 0 ? code.length : end + 2
      out += span('comment', esc(code.slice(i, stop)))
      i = stop
      continue
    }
    if (ch === '"' || ch === "'" || ch === '`') {
      let j = i + 1
      while (j < code.length) {
        if (code[j] === '\\') {
          j += 2
          continue
        }
        if (code[j] === ch) {
          j += 1
          break
        }
        j += 1
      }
      out += span('string', esc(code.slice(i, j)))
      i = j
      continue
    }
    if (/[0-9]/.test(ch) && !/[A-Za-z_]/.test(code[i - 1] ?? '')) {
      let j = i
      while (j < code.length && /[0-9a-fA-FxX._]/.test(code[j]!)) j += 1
      out += span('number', esc(code.slice(i, j)))
      i = j
      continue
    }
    if (/[A-Za-z_$]/.test(ch)) {
      let j = i
      while (j < code.length && /[A-Za-z0-9_$]/.test(code[j]!)) j += 1
      const word = code.slice(i, j)
      const call = code[j] === '(' || code[j] === '<'
      out += KEYWORDS.has(word)
        ? span('keyword', word)
        : call
          ? span('function', word)
          : esc(word)
      i = j
      continue
    }
    out += esc(ch)
    i += 1
  }
  return out
}
