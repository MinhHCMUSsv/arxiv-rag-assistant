/** @type {import('tailwindcss').Config} */
export default {
  content: ["./index.html", "./src/**/*.{js,ts,jsx,tsx}"],
  theme: {
    extend: {
      colors: {
        electric: "var(--color-electric)",
        "electric-hover": "var(--color-electric-hover)",
        carbon: "var(--color-carbon)",
        graphite: "var(--color-graphite)",
        pewter: "var(--color-pewter)",
        "silver-fog": "var(--color-silver-fog)",
        "light-ash": "var(--color-light-ash)",
        "cloud-gray": "var(--color-cloud-gray)",
        "pale-silver": "var(--color-pale-silver)",
        scrim: "var(--color-scrim)",
      },
      fontFamily: {
        display: ['"DM Sans"', "-apple-system", "Arial", "sans-serif"],
        sans: ['"DM Sans"', "-apple-system", "Arial", "sans-serif"],
        mono: ['"IBM Plex Mono"', "ui-monospace", "SFMono-Regular", "monospace"],
      },
      borderRadius: {
        btn: "4px",
        card: "12px",
      },
      transitionTimingFunction: {
        tesla: "cubic-bezier(0.5, 0, 0, 0.75)",
      },
      transitionDuration: {
        330: "330ms",
      },
    },
  },
  plugins: [],
};
