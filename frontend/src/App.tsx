import { lazy, Suspense, useEffect, useState } from "react";
import { Navbar, type PageTab } from "./components/Navbar";
import { fetchHealth } from "./lib/api";
import { ChatPage } from "./pages/ChatPage";

const ComparePage = lazy(() => import("./pages/ComparePage"));
const BenchmarkPage = lazy(() => import("./pages/BenchmarkPage"));

function PageFallback({ label }: { label: string }) {
  return (
    <main
      id="main-content"
      className="mx-auto max-w-[1383px] px-5 py-16 text-[14px] text-pewter sm:px-8"
      role="status"
      aria-live="polite"
    >
      Loading {label}...
    </main>
  );
}

export function App() {
  const [activeTab, setActiveTab] = useState<PageTab>("research");
  const [apiOnline, setApiOnline] = useState<boolean | null>(null);
  const [hasActiveChat, setHasActiveChat] = useState(false);
  const [queuedPrompt, setQueuedPrompt] = useState<string | null>(null);

  useEffect(() => {
    const controller = new AbortController();
    fetchHealth(controller.signal)
      .then((h) => setApiOnline(h.qdrant_connected))
      .catch((err) => {
        if ((err as Error).name !== "AbortError") {
          setApiOnline(false);
        }
      });
    return () => controller.abort();
  }, []);

  const handleAskFromCorpus = (query: string) => {
    setQueuedPrompt(query);
    setActiveTab("research");
  };

  const navSurface = activeTab === "research" && !hasActiveChat ? "dark" : "light";

  return (
    <div className="min-h-screen bg-white text-graphite">
      <a href="#main-content" className="skip-link">
        Skip to main content
      </a>
      <Navbar
        activeTab={activeTab}
        onSelectTab={setActiveTab}
        apiOnline={apiOnline}
        surface={navSurface}
      />
      {activeTab === "research" && (
        <ChatPage
          onThreadActiveChange={setHasActiveChat}
          initialQuery={queuedPrompt}
          onInitialQueryConsumed={() => setQueuedPrompt(null)}
        />
      )}
      {activeTab === "compare" && (
        <Suspense fallback={<PageFallback label="comparison workspace" />}>
          <ComparePage />
        </Suspense>
      )}
      {activeTab === "benchmark" && (
        <Suspense fallback={<PageFallback label="ablation study and corpus" />}>
          <BenchmarkPage onAskPaper={handleAskFromCorpus} />
        </Suspense>
      )}
    </div>
  );
}

export default App;
