/** @type {import('tailwindcss').Config} */
export default {
  content: ["./index.html", "./src/**/*.{js,ts,jsx,tsx}"],
  theme: {
    extend: {
      colors: {
        electric: "#3E6AE1",
        "electric-hover": "#3457B1",
        carbon: "#171A20",
        graphite: "#393C41",
        pewter: "#5C5E62",
        "silver-fog": "#8E8E8E",
        "light-ash": "#F4F4F4",
        "cloud-gray": "#EEEEEE",
        "pale-silver": "#D0D1D2",
      },
      fontFamily: {
        display: ['"Plus Jakarta Sans"', "Inter", "-apple-system", "Arial", "sans-serif"],
        sans: ["Inter", "-apple-system", "Arial", "sans-serif"],
        mono: ['"JetBrains Mono"', "ui-monospace", "SFMono-Regular", "monospace"],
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
