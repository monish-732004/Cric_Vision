/** @type {import('tailwindcss').Config} */
export default {
  content: ['./index.html', './src/**/*.{js,ts,jsx,tsx}'],
  theme: {
    extend: {
      colors: {
        bg:        '#0B0F19',
        surface:   '#141928',
        surface2:  '#1C2438',
        border:    '#2B3A55',
        fg:        '#DDE8F8',
        muted:     '#7A90B4',
        pitch:     '#34D87E',
        ball:      '#F0614A',
        sky:       '#5EADF5',
        gold:      '#F5C842',
      },
      fontFamily: {
        heading: ['Rajdhani', 'Space Grotesk', 'sans-serif'],
        body:    ['Inter', 'DM Sans', 'sans-serif'],
      },
      borderRadius: { DEFAULT: '8px', lg: '12px', xl: '16px' },
      boxShadow: {
        glow:       '0 0 20px rgba(52,216,126,0.15)',
        'glow-sky': '0 0 20px rgba(94,173,245,0.15)',
        'glow-ball':'0 0 20px rgba(240,97,74,0.15)',
      },
    },
  },
  plugins: [],
};
