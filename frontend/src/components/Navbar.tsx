import { ExternalLink, Menu, X } from "lucide-react";
import { useState } from "react";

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

  return (
    <header className="frosted-nav sticky top-0 z-40 border-b border-cloud-gray">
      <div className="mx-auto flex h-14 max-w-[1383px] items-center justify-between px-4 sm:px-8">
        {/* Spaced geometric wordmark — no decorative logo box */}
        <button
          type="button"
          onClick={() => onSelectTab("research")}
          className="font-display text-[15px] font-medium tracking-[0.22em] text-carbon transition-colors duration-330 ease-tesla hover:text-electric"
        >
          ARXIVMIND
        </button>

        {/* Centered horizontal nav */}
        <nav className="hidden items-center gap-1 md:flex" aria-label="Primary navigation">
          {NAV_ITEMS.map((item) => (
            <button
              key={item.id}
              type="button"
              onClick={() => onSelectTab(item.id)}
              className={`nav-btn ${activeTab === item.id ? "nav-btn-active" : ""}`}
            >
              {item.label}
            </button>
          ))}
        </nav>

        {/* Right subtle status + GitHub link */}
        <div className="hidden items-center gap-4 md:flex">
          <span className="flex items-center gap-2 text-[13px] font-normal text-pewter">
            <span
              className={`inline-block h-2 w-2 rounded-full ${
                apiOnline === true
                  ? "bg-electric"
                  : apiOnline === false
                    ? "bg-silver-fog"
                    : "bg-pale-silver"
              }`}
            />
            {apiOnline === true ? "45 papers indexed" : apiOnline === false ? "API offline" : "Connecting"}
          </span>
          <a
            href="https://github.com/MinhHCMUSsv/arxiv-rag-assistant"
            target="_blank"
            rel="noreferrer"
            className="flex items-center gap-1 text-[14px] font-normal text-pewter transition-colors duration-330 ease-tesla hover:text-carbon"
          >
            GitHub
            <ExternalLink className="h-3.5 w-3.5" />
          </a>
        </div>

        {/* Mobile menu button */}
        <button
          type="button"
          onClick={() => setMobileOpen((prev) => !prev)}
          className="nav-btn md:hidden"
          aria-label="Toggle menu"
        >
          {mobileOpen ? <X className="h-5 w-5" /> : <Menu className="h-5 w-5" />}
        </button>
      </div>

      {/* Mobile drawer */}
      {mobileOpen && (
        <div className="border-t border-cloud-gray bg-white px-4 py-3 md:hidden">
          <div className="flex flex-col gap-1">
            {NAV_ITEMS.map((item) => (
              <button
                key={item.id}
                type="button"
                onClick={() => {
                  onSelectTab(item.id);
                  setMobileOpen(false);
                }}
                className={`nav-btn text-left ${activeTab === item.id ? "nav-btn-active" : ""}`}
              >
                {item.label}
              </button>
            ))}
            <a
              href="https://github.com/MinhHCMUSsv/arxiv-rag-assistant"
              target="_blank"
              rel="noreferrer"
              className="nav-btn flex items-center gap-1.5 text-pewter"
            >
              GitHub Repository
              <ExternalLink className="h-3.5 w-3.5" />
            </a>
          </div>
        </div>
      )}
    </header>
  );
}
