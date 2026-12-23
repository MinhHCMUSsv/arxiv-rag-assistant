import { Menu, X } from "lucide-react";
import { useEffect, useState } from "react";

export type PageTab = "research" | "compare" | "benchmark";

interface NavbarProps {
  activeTab: PageTab;
  onSelectTab: (tab: PageTab) => void;
  apiOnline: boolean | null;
}

const NAV_ITEMS: { id: PageTab; label: string }[] = [
  { id: "research", label: "Research" },
  { id: "compare", label: "Compare" },
  { id: "benchmark", label: "Benchmark" },
];

export function Navbar({ activeTab, onSelectTab, apiOnline }: NavbarProps) {
  const [mobileOpen, setMobileOpen] = useState(false);

  useEffect(() => {
    if (!mobileOpen) return;
    const onKeyDown = (e: KeyboardEvent) => {
      if (e.key === "Escape") setMobileOpen(false);
    };
    window.addEventListener("keydown", onKeyDown);
    return () => window.removeEventListener("keydown", onKeyDown);
  }, [mobileOpen]);

  return (
    <header className="frosted-nav sticky top-0 z-40 border-b border-cloud-gray">
      <div className="mx-auto grid h-14 max-w-[1383px] grid-cols-2 items-center px-5 sm:px-8 md:grid-cols-3">
        {/* Left: spaced geometric wordmark */}
        <div className="flex items-center">
          <button
            type="button"
            onClick={() => {
              onSelectTab("research");
              setMobileOpen(false);
            }}
            className="min-h-[40px] font-display text-[14px] font-medium tracking-[0.24em] text-carbon transition-colors duration-330 ease-tesla hover:text-pewter"
          >
            ARXIVMIND
          </button>
        </div>

        {/* Center: flat sentence-case navigation */}
        <nav
          className="hidden items-center justify-center gap-1 md:flex"
          aria-label="Primary navigation"
        >
          {NAV_ITEMS.map((item) => {
            const active = activeTab === item.id;
            return (
              <button
                key={item.id}
                type="button"
                onClick={() => onSelectTab(item.id)}
                className={`nav-btn ${active ? "nav-btn-active" : ""}`}
                aria-current={active ? "page" : undefined}
              >
                {item.label}
              </button>
            );
          })}
        </nav>

        {/* Right: quiet status & source link */}
        <div className="hidden items-center justify-end gap-6 md:flex">
          <span className="flex items-center gap-2 text-[13px] font-normal text-pewter">
            <span
              aria-hidden="true"
              className={`inline-block h-1.5 w-1.5 rounded-full ${
                apiOnline === true
                  ? "bg-electric"
                  : apiOnline === false
                    ? "bg-pale-silver"
                    : "bg-silver-fog"
              }`}
            />
            {apiOnline === true
              ? "45 papers indexed"
              : apiOnline === false
                ? "Backend offline"
                : "Connecting"}
          </span>
          <a
            href="https://github.com/MinhHCMUSsv/arxiv-rag-assistant"
            target="_blank"
            rel="noreferrer"
            className="text-link text-[14px]"
          >
            GitHub
          </a>
        </div>

        {/* Mobile menu trigger — >= 44x44px touch target */}
        <div className="flex justify-end md:hidden">
          <button
            type="button"
            onClick={() => setMobileOpen((prev) => !prev)}
            className="nav-btn flex min-h-[44px] min-w-[44px] items-center justify-center p-0"
            aria-label={mobileOpen ? "Close navigation menu" : "Open navigation menu"}
            aria-expanded={mobileOpen}
            aria-controls="mobile-nav-drawer"
          >
            {mobileOpen ? (
              <X className="h-5 w-5" aria-hidden="true" />
            ) : (
              <Menu className="h-5 w-5" aria-hidden="true" />
            )}
          </button>
        </div>
      </div>

      {/* Mobile drawer */}
      {mobileOpen && (
        <nav
          id="mobile-nav-drawer"
          aria-label="Mobile navigation"
          className="border-t border-cloud-gray bg-white px-5 py-4 text-carbon md:hidden"
        >
          <div className="flex flex-col gap-1">
            {NAV_ITEMS.map((item) => {
              const active = activeTab === item.id;
              return (
                <button
                  key={item.id}
                  type="button"
                  onClick={() => {
                    onSelectTab(item.id);
                    setMobileOpen(false);
                  }}
                  aria-current={active ? "page" : undefined}
                  className={`nav-btn flex min-h-[44px] items-center text-left ${
                    active ? "nav-btn-active" : ""
                  }`}
                >
                  {item.label}
                </button>
              );
            })}
            <div className="mt-3 flex items-center justify-between border-t border-cloud-gray pt-3 text-[13px] text-pewter">
              <span>
                {apiOnline === true
                  ? "45 papers indexed"
                  : apiOnline === false
                    ? "Backend offline"
                    : "Connecting"}
              </span>
              <a
                href="https://github.com/MinhHCMUSsv/arxiv-rag-assistant"
                target="_blank"
                rel="noreferrer"
                className="py-2 text-carbon"
              >
                GitHub
              </a>
            </div>
          </div>
        </nav>
      )}
    </header>
  );
}
