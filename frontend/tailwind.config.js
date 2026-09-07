/** @type {import('tailwindcss').Config} */
export default {
  content: ['./index.html', './src/**/*.{js,jsx,ts,tsx}'],
  theme: {
    extend: {
      colors: {
        ink: {
          950: '#14120d',
          900: '#1b1811',
          800: '#241f16',
          700: '#332c1f',
          600: '#4a4130',
        },
        graphite: {
          // 600 is decoration only -- borders, rules, disabled marks. It measures
          // 4.10:1 on ink-950 and must never carry text.
          600: '#7d7565',
          // 500 upward all clear WCAG AA on both ink-950 and ink-900: 4.91, 6.07, 8.78.
          500: '#8a8271',
          400: '#9a9282',
          300: '#b8b1a2',
        },
        paper: '#efe9dc',
        signal: '#d8a343',
      },
      fontFamily: {
        sans: ['Bahnschrift', '"Segoe UI Variable Text"', '"Segoe UI"', 'system-ui', 'sans-serif'],
        mono: ['Consolas', '"SF Mono"', 'ui-monospace', 'monospace'],
      },
      fontSize: {
        micro: ['0.6875rem', { lineHeight: '1rem' }],
      },
      animation: {
        'fade-in': 'fadeIn 0.15s ease-out',
        'slide-up': 'slideUp 0.2s ease-out',
        'pulse-slow': 'pulse 2s ease-in-out infinite',
        rise: 'rise 0.22s cubic-bezier(0.16, 1, 0.3, 1) both',
      },
      keyframes: {
        fadeIn: { '0%': { opacity: '0' }, '100%': { opacity: '1' } },
        slideUp: {
          '0%': { opacity: '0', transform: 'translateY(8px)' },
          '100%': { opacity: '1', transform: 'translateY(0)' },
        },
        rise: {
          '0%': { opacity: '0', transform: 'translateY(6px)' },
          '100%': { opacity: '1', transform: 'translateY(0)' },
        },
      },
    },
  },
  plugins: [],
}
