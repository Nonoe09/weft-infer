import { Component, type ErrorInfo, type ReactNode } from 'react'

interface Props {
  children: ReactNode
  /** Reset the boundary when this key changes (e.g. the active view). */
  resetKey: string
}

interface State {
  error: string
}

/** Keeps one broken view from taking down the shell; shows the real message. */
export class ErrorBoundary extends Component<Props, State> {
  state: State = { error: '' }

  static getDerivedStateFromError(error: unknown): State {
    return { error: error instanceof Error ? error.message : 'render failed' }
  }

  componentDidCatch(error: Error, info: ErrorInfo): void {
    console.error('view crashed', error, info.componentStack)
  }

  componentDidUpdate(prev: Props): void {
    if (prev.resetKey !== this.props.resetKey && this.state.error) {
      this.setState({ error: '' })
    }
  }

  render(): ReactNode {
    if (!this.state.error) return this.props.children
    return (
      <div className="p-4">
        <div className="rounded-[var(--radius-md)] border border-[var(--error)] p-3">
          <p className="text-[12px] font-medium text-[var(--error-text)]">This view failed to render</p>
          <p className="mt-1 font-mono text-[11px] text-[var(--text-secondary)]">{this.state.error}</p>
          <button
            type="button"
            className="mt-2 text-[11px] underline underline-offset-2"
            onClick={() => this.setState({ error: '' })}
          >
            retry
          </button>
        </div>
      </div>
    )
  }
}
