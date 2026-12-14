// Offline syntax highlighting backed by a curated highlight.js core subset. Only the
// languages the console actually documents are registered, keeping the single-file
// bundle inside the gzip budget. Output is escaped by highlight.js and safe as innerHTML.

import hljs from 'highlight.js/lib/core'
import bash from 'highlight.js/lib/languages/bash'
import c from 'highlight.js/lib/languages/c'
import cpp from 'highlight.js/lib/languages/cpp'
import css from 'highlight.js/lib/languages/css'
import diff from 'highlight.js/lib/languages/diff'
import javascript from 'highlight.js/lib/languages/javascript'
import json from 'highlight.js/lib/languages/json'
import latex from 'highlight.js/lib/languages/latex'
import markdown from 'highlight.js/lib/languages/markdown'
import python from 'highlight.js/lib/languages/python'
import rust from 'highlight.js/lib/languages/rust'
import sql from 'highlight.js/lib/languages/sql'
import typescript from 'highlight.js/lib/languages/typescript'
import xml from 'highlight.js/lib/languages/xml'
import yaml from 'highlight.js/lib/languages/yaml'

const LANGUAGES = {
  bash,
  c,
  cpp,
  css,
  diff,
  javascript,
  json,
  latex,
  markdown,
  python,
  rust,
  sql,
  typescript,
  xml,
  yaml,
}

for (const [name, definition] of Object.entries(LANGUAGES)) {
  hljs.registerLanguage(name, definition)
}

const ALIASES: Record<string, string> = {
  py: 'python',
  python3: 'python',
  rs: 'rust',
  'c++': 'cpp',
  cc: 'cpp',
  cxx: 'cpp',
  h: 'cpp',
  hpp: 'cpp',
  hh: 'cpp',
  hxx: 'cpp',
  ts: 'typescript',
  tsx: 'typescript',
  js: 'javascript',
  jsx: 'javascript',
  mjs: 'javascript',
  cjs: 'javascript',
  sh: 'bash',
  zsh: 'bash',
  shell: 'bash',
  console: 'bash',
  yml: 'yaml',
  tex: 'latex',
  html: 'xml',
  svg: 'xml',
  xhtml: 'xml',
  md: 'markdown',
  postgres: 'sql',
  postgresql: 'sql',
  mysql: 'sql',
}

export function escapeHtml(value: string): string {
  return value
    .replace(/&/g, '&amp;')
    .replace(/</g, '&lt;')
    .replace(/>/g, '&gt;')
    .replace(/"/g, '&quot;')
    .replace(/'/g, '&#39;')
}

export function normalizeLanguage(language: string): string {
  const raw = language.trim().toLowerCase().replace(/^language-/, '')
  if (!raw) return ''
  if (Object.prototype.hasOwnProperty.call(LANGUAGES, raw)) return raw
  return ALIASES[raw] ?? ''
}

export function languageLabel(language: string): string {
  const raw = language.trim().toLowerCase().replace(/^language-/, '')
  if (!raw) return 'text'
  return normalizeLanguage(raw) || raw
}

/** Returns HTML with highlight.js token spans; unknown languages are escaped plain text. */
export function highlight(code: string, language: string): string {
  const canonical = normalizeLanguage(language)
  if (!canonical) return escapeHtml(code)
  try {
    return hljs.highlight(code, { language: canonical, ignoreIllegals: true }).value
  } catch {
    return escapeHtml(code)
  }
}
