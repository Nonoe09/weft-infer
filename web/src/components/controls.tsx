import type { ButtonHTMLAttributes, InputHTMLAttributes, ReactNode, SelectHTMLAttributes } from 'react'

type Variant = 'primary' | 'secondary' | 'ghost' | 'danger'

const VARIANTS: Record<Variant, string> = {
  primary: 'bg-[var(--accent)] text-[var(--text-inverse)] hover:opacity-90',
  secondary: 'bg-[var(--bg-wash)] text-[var(--text-primary)] hover:bg-[var(--bg-hover)]',
  ghost: 'bg-transparent text-[var(--text-secondary)] hover:bg-[var(--bg-hover)] hover:text-[var(--text-primary)]',
  danger: 'bg-[var(--error)] text-[var(--text-inverse)] hover:opacity-90',
}

export interface ButtonProps extends ButtonHTMLAttributes<HTMLButtonElement> {
  variant?: Variant
  size?: 'sm' | 'md'
  icon?: ReactNode
}

export function Button({
  variant = 'secondary',
  size = 'sm',
  icon,
  className = '',
  children,
  ...rest
}: ButtonProps) {
  const pad = size === 'sm' ? 'h-7 px-2.5 text-[12px]' : 'h-8 px-3 text-[13px]'
  return (
    <button
      type="button"
      className={`inline-flex shrink-0 items-center justify-center gap-1.5 rounded-full whitespace-nowrap font-medium transition-colors duration-[var(--dur-fast)] disabled:cursor-not-allowed disabled:opacity-40 ${pad} ${VARIANTS[variant]} ${className}`}
      {...rest}
    >
      {icon}
      {children}
    </button>
  )
}

export interface BadgeProps {
  tone?: 'neutral' | 'exact' | 'approx' | 'error' | 'accent'
  children: ReactNode
  title?: string
  className?: string
}

const TONES: Record<NonNullable<BadgeProps['tone']>, string> = {
  neutral: 'bg-[var(--bg-wash)] text-[var(--text-secondary)]',
  exact: 'bg-[var(--badge-exact-bg)] text-[var(--exact)]',
  approx: 'bg-[var(--badge-approx-bg)] text-[var(--approx)]',
  error: 'bg-[var(--badge-error-bg)] text-[var(--error-text)]',
  accent: 'bg-[var(--badge-accent-bg)] text-[var(--chart-1)]',
}

export function Badge({ tone = 'neutral', children, title, className = '' }: BadgeProps) {
  return (
    <span
      title={title}
      className={`inline-flex h-5 shrink-0 items-center gap-1 rounded-full px-2 text-[10px] leading-none font-medium whitespace-nowrap ${TONES[tone]} ${className}`}
    >
      {children}
    </span>
  )
}

export function Card({
  children,
  className = '',
}: {
  children: ReactNode
  className?: string
}) {
  return <div className={`loom-surface ${className}`}>{children}</div>
}

export function Field({ label, hint, children }: { label: string; hint?: string; children: ReactNode }) {
  return (
    <label className="flex min-w-0 flex-col gap-1.5">
      <span className="flex min-w-0 items-baseline justify-between gap-2 text-[11px] text-[var(--text-tertiary)]">
        <span className="min-w-0 truncate">{label}</span>
        {hint ? <span className="min-w-0 truncate text-[10px] text-[var(--text-tertiary)]">{hint}</span> : null}
      </span>
      {children}
    </label>
  )
}

export function TextInput({ className = '', ...rest }: InputHTMLAttributes<HTMLInputElement>) {
  return (
    <input
      className={`h-8 w-full min-w-0 rounded-[var(--radius-sm)] border-0 bg-[var(--bg-wash)] px-2.5 text-[12px] text-[var(--text-primary)] outline-none placeholder:text-[var(--text-tertiary)] placeholder:opacity-100 transition-colors focus:bg-[var(--bg-elevated)] ${className}`}
      {...rest}
    />
  )
}

export function Select({ className = '', children, ...rest }: SelectHTMLAttributes<HTMLSelectElement>) {
  return (
    <select
      className={`h-8 w-full min-w-0 rounded-[var(--radius-sm)] border-0 bg-[var(--bg-wash)] px-2.5 text-[12px] text-[var(--text-primary)] outline-none transition-colors focus:bg-[var(--bg-elevated)] ${className}`}
      {...rest}
    >
      {children}
    </select>
  )
}

export function SectionTitle({ children, right }: { children: ReactNode; right?: ReactNode }) {
  return (
    <div className="mb-2.5 flex min-w-0 items-center justify-between gap-2">
      <h2 className="min-w-0 truncate text-[12px] font-medium text-[var(--text-secondary)]">
        {children}
      </h2>
      {right ? <span className="flex shrink-0 items-center gap-1.5">{right}</span> : null}
    </div>
  )
}
