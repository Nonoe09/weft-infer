import type { ButtonHTMLAttributes, InputHTMLAttributes, ReactNode, SelectHTMLAttributes } from 'react'

type Variant = 'primary' | 'secondary' | 'ghost' | 'danger'

const VARIANTS: Record<Variant, string> = {
  primary:
    'bg-[var(--accent)] text-[var(--text-inverse)] border border-transparent hover:opacity-90',
  secondary:
    'bg-[var(--bg-elevated)] text-[var(--text-primary)] border border-[var(--border-strong)] hover:bg-[var(--bg-hover)]',
  ghost:
    'bg-transparent text-[var(--text-secondary)] border border-transparent hover:bg-[var(--bg-hover)] hover:text-[var(--text-primary)]',
  danger: 'bg-[var(--error)] text-[var(--text-inverse)] border border-transparent hover:opacity-90',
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
      className={`inline-flex items-center justify-center gap-1.5 rounded-[var(--radius-sm)] whitespace-nowrap font-medium transition-colors duration-[var(--dur-fast)] disabled:cursor-not-allowed disabled:opacity-40 ${pad} ${VARIANTS[variant]} ${className}`}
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
  neutral: 'border-[var(--border-strong)] bg-[var(--badge-neutral-bg)] text-[var(--text-secondary)]',
  exact: 'border-[var(--exact)] bg-[var(--badge-exact-bg)] text-[var(--exact)]',
  approx: 'border-[var(--approx)] bg-[var(--badge-approx-bg)] text-[var(--approx)]',
  error: 'border-[var(--error)] bg-[var(--badge-error-bg)] text-[var(--error-text)]',
  accent: 'border-[var(--chart-1)] bg-[var(--badge-accent-bg)] text-[var(--chart-1)]',
}

export function Badge({ tone = 'neutral', children, title, className = '' }: BadgeProps) {
  return (
    <span
      title={title}
      className={`inline-flex h-[18px] items-center gap-1 rounded-[4px] border px-1.5 text-[10px] leading-none font-medium uppercase tracking-[0.04em] ${TONES[tone]} ${className}`}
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
  return <div className={`panel rounded-[var(--radius-md)] ${className}`}>{children}</div>
}

export function Field({ label, hint, children }: { label: string; hint?: string; children: ReactNode }) {
  return (
    <label className="flex flex-col gap-1">
      <span className="flex items-baseline justify-between text-[11px] uppercase tracking-[0.04em] text-[var(--text-tertiary)]">
        {label}
        {hint ? <span className="normal-case tracking-normal text-[var(--text-tertiary)]">{hint}</span> : null}
      </span>
      {children}
    </label>
  )
}

export function TextInput({ className = '', ...rest }: InputHTMLAttributes<HTMLInputElement>) {
  return (
    <input
      className={`h-7 w-full rounded-[var(--radius-sm)] border border-[var(--border-subtle)] bg-[var(--bg-elevated)] px-2 text-[12px] text-[var(--text-primary)] outline-none placeholder:text-[var(--text-tertiary)] placeholder:opacity-100 transition-colors focus:border-[var(--border-strong)] ${className}`}
      {...rest}
    />
  )
}

export function Select({ className = '', children, ...rest }: SelectHTMLAttributes<HTMLSelectElement>) {
  return (
    <select
      className={`h-7 w-full rounded-[var(--radius-sm)] border border-[var(--border-subtle)] bg-[var(--bg-elevated)] px-2 text-[12px] text-[var(--text-primary)] outline-none transition-colors focus:border-[var(--border-strong)] ${className}`}
      {...rest}
    >
      {children}
    </select>
  )
}

export function SectionTitle({ children, right }: { children: ReactNode; right?: ReactNode }) {
  return (
    <div className="mb-2 flex items-center justify-between">
      <h2 className="text-[11px] font-semibold uppercase tracking-[0.08em] text-[var(--text-tertiary)]">
        {children}
      </h2>
      {right}
    </div>
  )
}
