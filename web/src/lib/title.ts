// Clean short titles derived from the first effective user prompt (mirrors Rust `title.rs`).

export function isDefaultTitle(title: string): boolean {
  const value = title.trim()
  return value.length === 0 || value === 'New session' || value === '新会话'
}

export function autoTitle(prompt: string): string {
  let clean = ''
  let pendingSpace = false
  for (const ch of prompt) {
    if (/\s/.test(ch)) {
      pendingSpace = true
      continue
    }
    if ('#*_`>~[](){}|'.includes(ch)) continue
    if (pendingSpace && clean.length > 0) clean += ' '
    pendingSpace = false
    clean += ch
  }
  const trimmed = clean
    .trim()
    .replace(/^[!"$%&',./:;<=>?@\\^`-]+|[!"$%&',./:;<=>?@\\^`-]+$/g, '')
    .trim()
  return Array.from(trimmed).slice(0, 24).join('').trim()
}
