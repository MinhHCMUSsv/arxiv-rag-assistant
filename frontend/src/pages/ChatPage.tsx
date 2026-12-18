import { ArrowUp, PanelRightOpen, RotateCcw, Square } from "lucide-react";
import { useEffect, useRef, useState } from "react";
import { InspectorPanel } from "../components/InspectorPanel";
import { MarkdownRenderer } from "../components/MarkdownRenderer";
import { streamChat } from "../lib/api";
import { RESEARCH_SAMPLE_PROMPTS } from "../lib/samplePrompts";
import type { ChatMessage, ConversationTurn } from "../lib/types";

export function ChatPage() {
  const [turns, setTurns] = useState<ConversationTurn[]>([]);
  const [input, setInput] = useState("");
  const [useCache, setUseCache] = useState(true);
  const [isStreaming, setIsStreaming] = useState(false);
  const [activeTurnId, setActiveTurnId] = useState<string | null>(null);
  const [inspectorTab, setInspectorTab] = useState<"trace" | "citations">("trace");
  const [selectedArxivId, setSelectedArxivId] = useState<string | null>(null);
  const [mobileInspectorOpen, setMobileInspectorOpen] = useState(false);
  const [errorMsg, setErrorMsg] = useState<string | null>(null);

  const abortRef = useRef<AbortController | null>(null);
  const scrollEndRef = useRef<HTMLDivElement | null>(null);

  useEffect(() => {
    scrollEndRef.current?.scrollIntoView({ behavior: "smooth" });
  }, [turns]);

  const activeAssistantTurn =
    turns.find((t) => t.id === activeTurnId && t.role === "assistant") ||
    [...turns].reverse().find((t) => t.role === "assistant");

  const handleStop = () => {
    abortRef.current?.abort();
    abortRef.current = null;
    setIsStreaming(false);
    setTurns((prev) => prev.map((t) => (t.isStreaming ? { ...t, isStreaming: false } : t)));
  };

  const handleClear = () => {
    handleStop();
    setTurns([]);
    setActiveTurnId(null);
    setSelectedArxivId(null);
    setErrorMsg(null);
  };

  const handleSend = async (overrideQuery?: string) => {
    const query = (overrideQuery ?? input).trim();
    if (!query || isStreaming) return;

    setErrorMsg(null);
    setInput("");
    setSelectedArxivId(null);

    const history: ChatMessage[] = turns
      .filter((t) => t.content.trim().length > 0)
      .slice(-8)
      .map((t) => ({ role: t.role, content: t.content }));

    const userTurnId = `u-${Date.now()}`;
    const assistantTurnId = `a-${Date.now() + 1}`;

    setTurns((prev) => [
      ...prev,
      { id: userTurnId, role: "user", content: query },
      {
        id: assistantTurnId,
        role: "assistant",
        content: "",
        citations: [],
        trace: [],
        isStreaming: true,
      },
    ]);
    setActiveTurnId(assistantTurnId);
    setInspectorTab("trace");
    setIsStreaming(true);

    const controller = new AbortController();
    abortRef.current = controller;

    try {
      await streamChat(
        { query, history, useCache },
        {
          onTraceStep: (step) => {
            setTurns((prev) =>
              prev.map((t) =>
                t.id === assistantTurnId ? { ...t, trace: [...(t.trace || []), step] } : t
              )
            );
          },
          onCitations: (citations) => {
            setTurns((prev) =>
              prev.map((t) => (t.id === assistantTurnId ? { ...t, citations } : t))
            );
          },
          onToken: (text) => {
            setTurns((prev) =>
              prev.map((t) =>
                t.id === assistantTurnId ? { ...t, content: t.content + text } : t
              )
            );
          },
          onDone: (finalRes) => {
            setTurns((prev) =>
              prev.map((t) =>
                t.id === assistantTurnId
                  ? {
                      ...t,
                      content: finalRes.answer || t.content,
                      citations: finalRes.citations,
                      trace: finalRes.trace,
                      route: finalRes.route,
                      verdict: finalRes.verdict,
                      cache_hit: finalRes.cache_hit,
                      total_latency_ms: finalRes.total_latency_ms,
                      model_used: finalRes.model_used,
                      isStreaming: false,
                    }
                  : t
              )
            );
          },
          onError: (msg) => {
            setErrorMsg(msg);
            setTurns((prev) =>
              prev.map((t) =>
                t.id === assistantTurnId
                  ? {
                      ...t,
                      content: t.content || `Unable to complete request: ${msg}`,
                      isStreaming: false,
                    }
                  : t
              )
            );
          },
        },
        controller.signal
      );
    } catch (err) {
      if ((err as Error).name !== "AbortError") {
        const msg = (err as Error).message || "Network error";
        setErrorMsg(msg);
      }
    } finally {
      setIsStreaming(false);
      abortRef.current = null;
      setTurns((prev) => prev.map((t) => (t.id === assistantTurnId ? { ...t, isStreaming: false } : t)));
    }
  };

  const handleCitationClick = (turnId: string, arxivId: string) => {
    setActiveTurnId(turnId);
    setSelectedArxivId(arxivId);
    setInspectorTab("citations");
    setMobileInspectorOpen(true);
  };

  return (
    <div className="mx-auto flex h-[calc(100vh-56px)] max-w-[1383px] flex-col lg:flex-row">
      {/* Main chat canvas */}
      <div className="relative flex min-w-0 flex-1 flex-col bg-white">
        <div className="flex-1 overflow-y-auto px-4 pb-36 pt-8 sm:px-10">
          {turns.length === 0 ? (
            <div className="mx-auto flex max-w-2xl flex-col items-center pt-10 text-center sm:pt-16">
              <h1 className="font-display text-[32px] font-medium leading-[1.2] text-carbon sm:text-[40px]">
                Cross-paper scientific intelligence
              </h1>
              <p className="mt-3 max-w-xl text-[15px] font-normal text-pewter">
                Query 45 curated arXiv papers across RAG, LLM Agents, and Document AI with Docling tables,
                Hybrid BM25 retrieval, LangGraph self-correction, and verified inline citations.
              </p>

              {/* 4 curated sample prompts — flat Light Ash cards, 0 shadow */}
              <div className="mt-10 grid w-full grid-cols-1 gap-3 text-left sm:grid-cols-2">
                {RESEARCH_SAMPLE_PROMPTS.map((sp) => (
                  <button
                    key={sp.id}
                    type="button"
                    onClick={() => handleSend(sp.query)}
                    className="group rounded-card bg-light-ash p-4 transition-colors duration-330 ease-tesla hover:bg-cloud-gray"
                  >
                    <div className="flex items-center justify-between">
                      <span className="font-mono text-[11.5px] font-medium text-electric">{sp.tag}</span>
                      <span className="text-[12px] text-silver-fog transition-colors duration-330 ease-tesla group-hover:text-carbon">
                        Run →
                      </span>
                    </div>
                    <div className="mt-1.5 text-[15px] font-medium text-carbon">{sp.title}</div>
                    <p className="mt-1 line-clamp-2 text-[13px] font-normal text-pewter">{sp.query}</p>
                  </button>
                ))}
              </div>
            </div>
          ) : (
            <div className="mx-auto max-w-3xl space-y-6">
              {turns.map((turn) => (
                <div key={turn.id} className={turn.role === "user" ? "flex justify-end" : ""}>
                  {turn.role === "user" ? (
                    <div className="max-w-[85%] rounded-card bg-light-ash px-4 py-3 text-[14px] font-normal text-carbon">
                      {turn.content}
                    </div>
                  ) : (
                    <div
                      onClick={() => setActiveTurnId(turn.id)}
                      className={`rounded-card p-1 transition-colors duration-330 ease-tesla ${
                        activeAssistantTurn?.id === turn.id ? "bg-white" : "bg-white"
                      }`}
                    >
                      {/* Compact metadata header */}
                      <div className="mb-2.5 flex flex-wrap items-center justify-between gap-2 text-[12px] text-pewter">
                        <div className="flex items-center gap-2 font-mono">
                          <span className="font-medium text-carbon">ArXivMind</span>
                          {turn.route && <span>· {turn.route}</span>}
                          {turn.cache_hit && turn.cache_hit !== "none" && (
                            <span className="text-electric">· {turn.cache_hit} cache hit</span>
                          )}
                          {turn.total_latency_ms !== undefined && (
                            <span>· {(turn.total_latency_ms / 1000).toFixed(2)}s</span>
                          )}
                        </div>
                        <div className="flex items-center gap-2">
                          {turn.citations && turn.citations.length > 0 && (
                            <button
                              type="button"
                              onClick={(e) => {
                                e.stopPropagation();
                                setActiveTurnId(turn.id);
                                setSelectedArxivId(null);
                                setInspectorTab("citations");
                                setMobileInspectorOpen(true);
                              }}
                              className="rounded-btn bg-light-ash px-2 py-0.5 text-[12px] font-medium text-electric transition-colors duration-330 ease-tesla hover:bg-electric hover:text-white"
                            >
                              {turn.citations.length} citations
                            </button>
                          )}
                          <button
                            type="button"
                            onClick={(e) => {
                              e.stopPropagation();
                              setActiveTurnId(turn.id);
                              setInspectorTab("trace");
                              setMobileInspectorOpen(true);
                            }}
                            className="rounded-btn bg-light-ash px-2 py-0.5 text-[12px] text-pewter transition-colors duration-330 ease-tesla hover:text-carbon lg:hidden"
                          >
                            Trace
                          </button>
                        </div>
                      </div>

                      {/* Live progress pill before first token arrives */}
                      {turn.isStreaming && !turn.content ? (
                        <div className="rounded-btn bg-light-ash px-3.5 py-2.5 text-[13px] text-pewter">
                          {turn.trace && turn.trace.length > 0
                            ? `Executing: ${turn.trace[turn.trace.length - 1].summary}`
                            : "Initializing LangGraph Corrective RAG..."}
                        </div>
                      ) : (
                        <MarkdownRenderer
                          content={turn.content}
                          onCitationClick={(aid) => handleCitationClick(turn.id, aid)}
                        />
                      )}
                    </div>
                  )}
                </div>
              ))}
              <div ref={scrollEndRef} />
            </div>
          )}

          {errorMsg && (
            <div className="mx-auto mt-4 max-w-3xl rounded-btn border border-pale-silver bg-light-ash px-4 py-2.5 text-[13px] text-carbon">
              {errorMsg}
            </div>
          )}
        </div>

        {/* Persistent bottom chat bar — straight from DESIGN.md */}
        <div className="border-t border-cloud-gray bg-white px-4 py-3 sm:px-8">
          <div className="mx-auto max-w-3xl">
            <form
              onSubmit={(e) => {
                e.preventDefault();
                handleSend();
              }}
              className="flex items-center gap-2 rounded-btn border border-pale-silver bg-white px-3 py-1.5 transition-colors duration-330 ease-tesla focus-within:border-carbon"
            >
              <input
                type="text"
                value={input}
                onChange={(e) => setInput(e.target.value)}
                placeholder="Ask a research question across 45 arXiv papers (English or Vietnamese)..."
                className="flex-1 bg-transparent py-1.5 text-[14px] text-carbon placeholder:text-silver-fog focus:outline-none"
                disabled={isStreaming}
                maxLength={1200}
              />
              {isStreaming ? (
                <button
                  type="button"
                  onClick={handleStop}
                  className="btn-secondary flex items-center gap-1.5 px-3"
                  aria-label="Stop generation"
                >
                  <Square className="h-3.5 w-3.5" />
                  Stop
                </button>
              ) : (
                <button
                  type="submit"
                  disabled={!input.trim()}
                  className="btn-primary flex items-center gap-1.5 px-4"
                >
                  Ask
                  <ArrowUp className="h-4 w-4" />
                </button>
              )}
            </form>

            <div className="mt-2 flex flex-wrap items-center justify-between gap-2 text-[12px] text-pewter">
              <div className="flex items-center gap-4">
                <label className="flex cursor-pointer items-center gap-1.5">
                  <input
                    type="checkbox"
                    checked={useCache}
                    onChange={(e) => setUseCache(e.target.checked)}
                    className="h-3.5 w-3.5 accent-electric"
                  />
                  2-Tier Semantic Cache
                </label>
                {turns.length > 0 && (
                  <button
                    type="button"
                    onClick={handleClear}
                    className="flex items-center gap-1 text-pewter transition-colors duration-330 ease-tesla hover:text-carbon"
                  >
                    <RotateCcw className="h-3 w-3" />
                    New thread
                  </button>
                )}
              </div>
              <button
                type="button"
                onClick={() => setMobileInspectorOpen(true)}
                className="flex items-center gap-1 text-electric lg:hidden"
              >
                <PanelRightOpen className="h-3.5 w-3.5" />
                Inspector
              </button>
            </div>
          </div>
        </div>
      </div>

      {/* Right desktop inspector panel (fixed width, flat Light Ash surface) */}
      <div className="hidden w-[380px] shrink-0 border-l border-cloud-gray lg:block xl:w-[420px]">
        <InspectorPanel
          activeTab={inspectorTab}
          onTabChange={setInspectorTab}
          trace={activeAssistantTurn?.trace || []}
          citations={activeAssistantTurn?.citations || []}
          selectedArxivId={selectedArxivId}
          onSelectArxivId={setSelectedArxivId}
          route={activeAssistantTurn?.route}
          verdict={activeAssistantTurn?.verdict}
          cacheHit={activeAssistantTurn?.cache_hit}
          totalLatencyMs={activeAssistantTurn?.total_latency_ms}
          modelUsed={activeAssistantTurn?.model_used}
          isStreaming={activeAssistantTurn?.isStreaming}
        />
      </div>

      {/* Mobile slide-over inspector */}
      {mobileInspectorOpen && (
        <div className="fixed inset-0 z-50 flex justify-end bg-[#808080]/65 lg:hidden">
          <div className="h-full w-full max-w-md bg-light-ash">
            <InspectorPanel
              activeTab={inspectorTab}
              onTabChange={setInspectorTab}
              trace={activeAssistantTurn?.trace || []}
              citations={activeAssistantTurn?.citations || []}
              selectedArxivId={selectedArxivId}
              onSelectArxivId={setSelectedArxivId}
              route={activeAssistantTurn?.route}
              verdict={activeAssistantTurn?.verdict}
              cacheHit={activeAssistantTurn?.cache_hit}
              totalLatencyMs={activeAssistantTurn?.total_latency_ms}
              modelUsed={activeAssistantTurn?.model_used}
              isStreaming={activeAssistantTurn?.isStreaming}
              onCloseMobile={() => setMobileInspectorOpen(false)}
            />
          </div>
        </div>
      )}
    </div>
  );
}
