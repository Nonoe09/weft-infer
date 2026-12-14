// The Loom mark: three warp threads bending around two weft passes.
export function WeftMark({ size = 24, className = '' }: { size?: number; className?: string }) {
  return (
    <svg
      width={size}
      height={size}
      viewBox="0 0 32 32"
      fill="none"
      aria-hidden="true"
      className={className}
    >
      <path
        d="M5 8.5c0 8 3.5 15 11 15s11-7 11-15"
        stroke="currentColor"
        strokeWidth="1.6"
        strokeLinecap="round"
        opacity="0.45"
      />
      <path
        d="M8.5 6.5v9.2c0 4.6 2.3 8.3 7.5 8.3s7.5-3.7 7.5-8.3V6.5"
        stroke="currentColor"
        strokeWidth="1.6"
        strokeLinecap="round"
      />
      <path d="M4 12.2h24M4 19.2h24" stroke="var(--amber)" strokeWidth="1.2" strokeLinecap="round" />
      <circle cx="16" cy="15.7" r="2.1" fill="var(--accent)" />
    </svg>
  )
}
