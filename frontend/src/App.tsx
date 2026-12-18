import { useEffect, useState } from "react";
import { Navbar, type PageTab } from "./components/Navbar";
import { fetchHealth } from "./lib/api";
import { BenchmarkPage } from "./pages/BenchmarkPage";
import { ChatPage } from "./pages/ChatPage";
import { ComparePage } from "./pages/ComparePage";

export function App() {
  const [activeTab, setActiveTab] = useState<PageTab>("research");
  const [apiOnline, setApiOnline] = useState<boolean | null>(null);

  useEffect(() => {
    fetchHealth()
      .then((h) => setApiOnline(h.qdrant_connected))
      .catch(() => setApiOnline(false));
  }, []);

  return (
    <div className="min-h-screen bg-white text-graphite">
      <Navbar activeTab={activeTab} onSelectTab={setActiveTab} apiOnline={apiOnline} />
      {activeTab === "research" && <ChatPage />}
      {activeTab === "compare" && <ComparePage />}
      {activeTab === "benchmark" && <BenchmarkPage />}
    </div>
  );
}

export default App;
