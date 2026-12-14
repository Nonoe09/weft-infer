declare module 'katex' {
  export interface KatexOptions {
    displayMode?: boolean
    output?: 'html' | 'mathml' | 'htmlAndMathml'
    throwOnError?: boolean
    strict?: boolean | 'ignore' | 'warn' | 'error'
    trust?: boolean
    errorColor?: string
    macros?: Record<string, string>
  }

  export interface KatexStatic {
    renderToString(tex: string, options?: KatexOptions): string
  }

  const katex: KatexStatic
  export default katex
}
