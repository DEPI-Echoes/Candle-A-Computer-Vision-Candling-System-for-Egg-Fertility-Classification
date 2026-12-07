import React from 'react'

export const CandleLogo: React.FC<{ size?: number; className?: string }> = ({
  size = 34,
  className = '',
}) => (
  <svg
    width={size}
    height={size}
    viewBox="0 0 64 64"
    fill="none"
    xmlns="http://www.w3.org/2000/svg"
    className={className}
    aria-label="Candle logo"
  >
    <defs>
      <radialGradient id="candleLogoGlow" cx="50%" cy="44%" r="48%">
        <stop offset="0%" stopColor="#FFB65C" stopOpacity="0.9" />
        <stop offset="60%" stopColor="#FFB65C" stopOpacity="0.22" />
        <stop offset="100%" stopColor="#FFB65C" stopOpacity="0" />
      </radialGradient>
    </defs>
    <rect width="64" height="64" rx="16" fill="#0D1520" stroke="#233246" strokeWidth="1.5" />
    <circle cx="32" cy="31" r="22" fill="url(#candleLogoGlow)" />
    <path
      d="M32 11C23.6 11 17.5 24.5 17.5 36.2C17.5 45.2 23.5 51.5 32 51.5C40.5 51.5 46.5 45.2 46.5 36.2C46.5 24.5 40.4 11 32 11Z"
      fill="#111B28"
      fillOpacity="0.72"
      stroke="#FFB65C"
      strokeWidth="2.3"
    />
    <path
      d="M23.5 34.5C26 30.8 29 29.2 32 29.2C35 29.2 38 30.8 40.5 34.5"
      stroke="#2DD4BF"
      strokeWidth="2.1"
      strokeLinecap="round"
    />
    <circle cx="32" cy="23.5" r="2.8" fill="#FFB65C" />
  </svg>
)

export const HeroCandlingIllustration: React.FC<{ className?: string }> = ({ className = '' }) => (
  <svg
    viewBox="0 0 360 260"
    fill="none"
    xmlns="http://www.w3.org/2000/svg"
    className={className}
    aria-hidden="true"
  >
    <defs>
      <radialGradient id="heroBeam" cx="50%" cy="54%" r="48%">
        <stop offset="0%" stopColor="#FFB65C" stopOpacity="0.38" />
        <stop offset="55%" stopColor="#2DD4BF" stopOpacity="0.10" />
        <stop offset="100%" stopColor="#080D14" stopOpacity="0" />
      </radialGradient>
      <linearGradient id="eggFill" x1="180" y1="36" x2="180" y2="210" gradientUnits="userSpaceOnUse">
        <stop offset="0%" stopColor="#162333" stopOpacity="0.9" />
        <stop offset="65%" stopColor="#3B2A1E" stopOpacity="0.78" />
        <stop offset="100%" stopColor="#FFB65C" stopOpacity="0.35" />
      </linearGradient>
    </defs>
    <circle cx="180" cy="135" r="120" fill="url(#heroBeam)" />
    {/* Precision scanner rings */}
    <circle cx="180" cy="128" r="96" stroke="#233246" strokeDasharray="5 6" strokeWidth="1.2" />
    <circle cx="180" cy="128" r="76" stroke="#2DD4BF" strokeOpacity="0.28" strokeWidth="1" />
    {/* Bounding box corners */}
    <path d="M108 56V38H126" stroke="#2DD4BF" strokeWidth="2.2" strokeLinecap="round" />
    <path d="M234 38H252V56" stroke="#2DD4BF" strokeWidth="2.2" strokeLinecap="round" />
    <path d="M108 200V218H126" stroke="#2DD4BF" strokeWidth="2.2" strokeLinecap="round" />
    <path d="M234 218H252V200" stroke="#2DD4BF" strokeWidth="2.2" strokeLinecap="round" />
    {/* Candled egg silhouette */}
    <path
      d="M180 42C143 42 120 96 120 144C120 183 145 208 180 208C215 208 240 183 240 144C240 96 217 42 180 42Z"
      fill="url(#eggFill)"
      stroke="#FFB65C"
      strokeWidth="2.2"
    />
    {/* Subtle candling beam base */}
    <ellipse cx="180" cy="216" rx="44" ry="7" fill="#FFB65C" fillOpacity="0.28" />
    <line x1="126" y1="128" x2="234" y2="128" stroke="#2DD4BF" strokeOpacity="0.55" strokeDasharray="3 4" />
    <circle cx="180" cy="108" r="9" fill="#FFB65C" fillOpacity="0.85" />
    <circle cx="180" cy="108" r="17" stroke="#FFB65C" strokeOpacity="0.38" />
  </svg>
)
