import { ArrowUp, PanelRightClose, PanelRightOpen, RotateCcw, Square } from "lucide-react";
import { lazy, memo, Suspense, useCallback, useEffect, useRef, useState } from "react";
import { PipelineSchematic } from "../components/PipelineSchematic";
import { streamChat } from "../lib/api";
import { RESEARCH_SAMPLE_PROMPTS } from "../lib/samplePrompts";
import type { ChatMessage, ConversationTurn } from "../lib/types";

const MarkdownRenderer = lazy(() => import("../components/MarkdownRenderer"));
const InspectorPanel = lazy(() => import("../components/InspectorPanel"));

interface ChatPageProps {
  onThreadActiveChange?: (active: boolean) => void;
  initialQuery?: string | null;
  onInitialQueryConsumed?: () => void;
}

const MAX_QUERY_LEN = 1200;

const ROUTE_SHORT: Record<string, string> = {
  single_paper: "Single paper",
  cross_paper: "Cross-paper",
  general_corpus: "Corpus-wide",
  out_of_scope: "Out of scope",
};

interface AssistantTurnRowProps {
  turn: ConversationTurn;
  isActive: boolean;
  onOpenCitations: (turnId: string) => void;
  onOpenTrace: (turnId: string) => void;
  onCitationClick: (turnId: string, arxivId: string) => void;
}

const AssistantTurnRow = memo(function AssistantTurnRow({
  turn,
  isActive,
  onOpenCitations,
  onOpenTrace,
  onCitationClick,
}: AssistantTurnRowProps) {
  const handleCitation = useCallback(
    (arxivId: string) => onCitationClick(turn.id, arxivId),
    [onCitationClick, turn.id]
  );

  return (
    <article
      className={`min-w-0 border-b border-cloud-gray pb-8 transition-opacity duration-330 ease-tesla ${
        isActive ? "" : "opacity-85 hover:opacity-100"
      }`}
    >
      <div className="mb-3 flex flex-wrap items-center justify-between gap-3 text-[12.5px] text-pewter">
        <div className="flex flex-wrap items-center gap-x-4 gap-y-1">
          <span className="font-medium text-carbon">ArXivMind</span>
          {turn.route && <span>{ROUTE_SHORT[turn.route] || turn.route}</span>}
          {turn.cache_hit && turn.cache_hit !== "none" && (
            <span className="font-medium text-electric">{turn.cache_hit} cache</span>
          )}
          {turn.total_latency_ms !== undefined && (
            <span className="tabular-data font-mono text-[12px]">
              {(turn.total_latency_ms / 1000).toFixed(2)}s
            </span>
          )}
        </div>

        <div className="flex items-center gap-4">
          {turn.citations && turn.citations.length > 0 && (
            <button
              type="button"
              onClick={() => onOpenCitations(turn.id)}
              className="text-link py-1.5 text-[12.5px]"
            >
              Evidence ({turn.citations.length})
            </button>
          )}
          <button
            type="button"
            onClick={() => onOpenTrace(turn.id)}
            className="text-link py-1.5 text-[12.5px]"
          >
            Trace
          </button>
        </div>
      </div>

      {turn.isStreaming && !turn.content ? (
        <div
          role="status"
          aria-live="polite"
          className="rounded-btn bg-light-ash px-4 py-3 text-[13.5px] text-graphite"
        >
          {turn.trace && turn.trace.length > 0
            ? turn.trace[turn.trace.length - 1].summary
            : "Starting LangGraph Corrective RAG..."}
        </div>
      ) : (
        <Suspense
          fallback={
            <div className="whitespace-pre-wrap text-[14.5px] leading-relaxed text-graphite">
              {turn.content}
            </div>
          }
        >
          <MarkdownRenderer content={turn.content} onCitationClick={handleCitation} />
        </Suspense>
      )}
    </article>
  );
});

export function ChatPage({
  onThreadActiveChange,
  initialQuery,
  onInitialQueryConsumed,
}: ChatPageProps) {
  const [turns, setTurns] = useState<ConversationTurn[]>([]);
  const [input, setInput] = useState("");
  const [useCache, setUseCache] = useState(true);
  const [isStreaming, setIsStreaming] = useState(false);
  const [activeTurnId, setActiveTurnId] = useState<string | null>(null);
  const [inspectorTab, setInspectorTab] = useState<"trace" | "citations">("trace");
  const [inspectorOpen, setInspectorOpen] = useState(true);
  const [selectedArxivId, setSelectedArxivId] = useState<string | null>(null);
  const [mobileInspectorOpen, setMobileInspectorOpen] = useState(false);
  const [errorMsg, setErrorMsg] = useState<string | null>(null);
  const [validationMsg, setValidationMsg] = useState<string | null>(null);
  const [lastFailedQuery, setLastFailedQuery] = useState<string | null>(null);

  const abortRef = useRef<AbortController | null>(null);
  const scrollContainerRef = useRef<HTMLDivElement | null>(null);
  const turnsRef = useRef<ConversationTurn[]>(turns);
  const rafIdRef = useRef<number | null>(null);
  const tokenBufferRef = useRef<{ turnId: string; text: string } | null>(null);
  turnsRef.current = turns;

  useEffect(() => {
    onThreadActiveChange?.(turns.length > 0);
  }, [turns.length, onThreadActiveChange]);

  // Abort any in-flight SSE stream & cancel pending rAF on unmount
  useEffect(() => {
    return () => {
      abortRef.current?.abort();
      if (rafIdRef.current !== null) {
        window.cancelAnimationFrame(rafIdRef.current);
      }
    };
  }, []);

  // Close mobile inspector dialog on Escape
  useEffect(() => {
    if (!mobileInspectorOpen) return;
    const onKeyDown = (e: KeyboardEvent) => {
      if (e.key === "Escape") setMobileInspectorOpen(false);
    };
    window.addEventListener("keydown", onKeyDown);
    return () => window.removeEventListener("keydown", onKeyDown);
  }, [mobileInspectorOpen]);

  // Smart sticky-bottom scrolling: only scrolls when user is already near bottom
  const scrollToBottomIfSticky = useCallback((force = false) => {
    const el = scrollContainerRef.current;
    if (!el) return;
    const distanceFromBottom = el.scrollHeight - el.scrollTop - el.clientHeight;
    if (force || distanceFromBottom < 140) {
      el.scrollTop = el.scrollHeight;
    }
  }, []);

  useEffect(() => {
    if (turns.length === 0) return;
    scrollToBottomIfSticky(false);
  }, [turns, scrollToBottomIfSticky]);

  const flushBufferedTokens = useCallback(() => {
    if (rafIdRef.current !== null) {
      window.cancelAnimationFrame(rafIdRef.current);
      rafIdRef.current = null;
    }
    const pending = tokenBufferRef.current;
    if (!pending || !pending.text) return;
    tokenBufferRef.current = null;
    const { turnId, text } = pending;
    setTurns((prev) =>
      prev.map((t) => (t.id === turnId ? { ...t, content: t.content + text } : t))
    );
  }, []);

  const activeAssistantTurn =
    turns.find((t) => t.id === activeTurnId && t.role === "assistant") ||
    [...turns].reverse().find((t) => t.role === "assistant");

  const handleStop = () => {
    flushBufferedTokens();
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
    setValidationMsg(null);
    setLastFailedQuery(null);
  };

  const handleSend = useCallback(
    async (overrideQuery?: string) => {
      const raw = overrideQuery ?? input;
      const query = raw.trim();
      if (isStreaming) return;

      if (query.length < 2) {
        setValidationMsg("Enter at least 2 characters to ask a research question.");
        return;
      }
      if (query.length > MAX_QUERY_LEN) {
        setValidationMsg(`Questions must be ${MAX_QUERY_LEN} characters or fewer.`);
        return;
      }

      setValidationMsg(null);
      setErrorMsg(null);
      setLastFailedQuery(null);
      setInput("");
      setSelectedArxivId(null);

      const history: ChatMessage[] = turnsRef.current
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
      window.requestAnimationFrame(() => scrollToBottomIfSticky(true));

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
              if (!text) return;
              if (tokenBufferRef.current && tokenBufferRef.current.turnId === assistantTurnId) {
                tokenBufferRef.current.text += text;
              } else {
                tokenBufferRef.current = { turnId: assistantTurnId, text };
              }
              if (rafIdRef.current === null) {
                rafIdRef.current = window.requestAnimationFrame(flushBufferedTokens);
              }
            },
            onDone: (finalRes) => {
              flushBufferedTokens();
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
              flushBufferedTokens();
              setErrorMsg(msg);
              setLastFailedQuery(query);
              setTurns((prev) =>
                prev.map((t) =>
                  t.id === assistantTurnId
                    ? {
                        ...t,
                        content: t.content || `Request failed: ${msg}`,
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
          const msg = (err as Error).message || "Network error while streaming response.";
          setErrorMsg(msg);
          setLastFailedQuery(query);
        }
      } finally {
        flushBufferedTokens();
        setIsStreaming(false);
        abortRef.current = null;
        setTurns((prev) =>
          prev.map((t) => (t.id === assistantTurnId ? { ...t, isStreaming: false } : t))
        );
      }
    },
    [input, isStreaming, useCache, flushBufferedTokens, scrollToBottomIfSticky]
  );

  useEffect(() => {
    if (initialQuery && !isStreaming) {
      const q = initialQuery;
      onInitialQueryConsumed?.();
      handleSend(q);
    }
  }, [initialQuery, isStreaming, handleSend, onInitialQueryConsumed]);

  const handleCitationClick = useCallback((turnId: string, arxivId: string) => {
    setActiveTurnId(turnId);
    setSelectedArxivId(arxivId);
    setInspectorTab("citations");
    setInspectorOpen(true);
    setMobileInspectorOpen(true);
  }, []);

  const handleOpenCitations = useCallback((turnId: string) => {
    setActiveTurnId(turnId);
    setSelectedArxivId(null);
    setInspectorTab("citations");
    setInspectorOpen(true);
    setMobileInspectorOpen(true);
  }, []);

  const handleOpenTrace = useCallback((turnId: string) => {
    setActiveTurnId(turnId);
    setInspectorTab("trace");
    setInspectorOpen(true);
    setMobileInspectorOpen(true);
  }, []);

  /* -----------------------------------------------------------------------
   * MODE A — SHOWROOM ENTRY (Zero markdown/inspector JS loaded upfront)
   * ----------------------------------------------------------------------- */
  if (turns.length === 0) {
    return (
      <main id="main-content">
        <section className="bg-carbon px-5 pb-14 pt-16 text-white sm:px-8 sm:pb-20 sm:pt-24">
          <div className="mx-auto max-w-[960px] text-center">
            <h1 className="font-display text-[30px] font-medium leading-[1.18] text-white sm:text-[40px]">
              Cross-paper scientific intelligence
            </h1>
            <p className="mx-auto mt-4 max-w-[580px] text-[15px] font-normal leading-[1.55] text-white/75 sm:text-[16px]">
              Query 45 curated arXiv papers across RAG, LLM Agents, and Document AI with intact
              Docling tables, hybrid retrieval, and verifiable inline citations.
            </p>

            <form
              onSubmit={(e) => {
                e.preventDefault();
                handleSend();
              }}
              noValidate
              className="mx-auto mt-9 flex max-w-[680px] flex-col gap-2.5 sm:flex-row"
            >
              <label htmlFor="showroom-query" className="sr-only">
                Ask a research question across 45 arXiv papers
              </label>
              <input
                id="showroom-query"
                type="text"
                value={input}
                onChange={(e) => {
                  setInput(e.target.value);
                  if (validationMsg) setValidationMsg(null);
                }}
                placeholder="Ask a research question in English or Vietnamese..."
                aria-invalid={Boolean(validationMsg)}
                aria-describedby={validationMsg ? "showroom-query-error" : undefined}
                className="input-field min-h-[44px] flex-1 rounded-btn border border-transparent bg-white px-4 py-2.5 text-[16px] text-carbon transition-colors duration-330 ease-tesla focus:border-electric focus:outline-none sm:text-[14px]"
                maxLength={MAX_QUERY_LEN}
              />
              <button
                type="submit"
                className="btn-primary flex items-center justify-center gap-2 px-6 sm:w-[152px]"
              >
                Ask
                <ArrowUp className="h-4 w-4" aria-hidden="true" />
              </button>
            </form>

            {validationMsg && (
              <p
                id="showroom-query-error"
                role="alert"
                className="mx-auto mt-2.5 max-w-[680px] text-left text-[13px] text-white/85"
              >
                {validationMsg}
              </p>
            )}

            <div className="mt-4 flex flex-wrap items-center justify-center gap-x-6 gap-y-2 text-[13px] text-white/75">
              <label className="flex min-h-[36px] cursor-pointer items-center gap-2 py-1 transition-colors duration-330 ease-tesla hover:text-white">
                <input
                  type="checkbox"
                  checked={useCache}
                  onChange={(e) => setUseCache(e.target.checked)}
                  className="h-4 w-4 accent-electric"
                />
                Use 2-Tier Semantic Cache
              </label>
              <span className="hidden text-white/65 sm:inline">
                4,417 contextual chunks and 499 Markdown tables
              </span>
            </div>

            <div className="mt-12 border-t border-white/10 pt-10 sm:mt-16">
              <PipelineSchematic />
            </div>
          </div>
        </section>

        <section className="bg-white px-5 py-14 sm:px-8 sm:py-20">
          <div className="mx-auto max-w-[960px]">
            <div className="flex flex-col justify-between gap-2 sm:flex-row sm:items-baseline">
              <h2 className="text-[17px] font-medium text-carbon">Try a benchmark question</h2>
              <p className="text-[13.5px] text-pewter">
                Each prompt exercises a distinct stage of the Corrective RAG pipeline.
              </p>
            </div>

            <div className="mt-6 grid grid-cols-1 gap-x-10 gap-y-2 md:grid-cols-2">
              {RESEARCH_SAMPLE_PROMPTS.map((sp) => (
                <button
                  key={sp.id}
                  type="button"
                  onClick={() => handleSend(sp.query)}
                  className="group min-w-0 border-t border-cloud-gray px-2 py-6 text-left transition-colors duration-330 ease-tesla hover:bg-light-ash"
                >
                  <div className="text-[12.5px] font-normal text-pewter">{sp.category}</div>
                  <div className="mt-1.5 break-words text-[17px] font-medium text-carbon transition-colors duration-330 ease-tesla group-hover:text-electric">
                    {sp.title}
                  </div>
                  <p className="mt-2 line-clamp-2 max-w-[54ch] text-[14px] leading-relaxed text-pewter">
                    {sp.query}
                  </p>
                </button>
              ))}
            </div>
          </div>
        </section>
      </main>
    );
  }

  /* -----------------------------------------------------------------------
   * MODE B — FOCUSED RESEARCH STUDIO
   * ----------------------------------------------------------------------- */
  return (
    <main
      id="main-content"
      className="chat-shell-height mx-auto flex max-w-[1383px] flex-col bg-white lg:flex-row"
    >
      <div className="relative flex min-w-0 flex-1 flex-col bg-white">
        <div ref={scrollContainerRef} className="flex-1 overflow-y-auto px-5 pb-12 pt-8 sm:px-10">
          <div className="mx-auto max-w-[720px] space-y-8">
            {turns.map((turn) => (
              <div key={turn.id} className="min-w-0">
                {turn.role === "user" ? (
                  <div className="flex justify-end">
                    <div className="max-w-[85%] break-words rounded-btn bg-light-ash px-4 py-3 text-[14.5px] leading-relaxed text-carbon">
                      {turn.content}
                    </div>
                  </div>
                ) : (
                  <AssistantTurnRow
                    turn={turn}
                    isActive={activeAssistantTurn?.id === turn.id}
                    onOpenCitations={handleOpenCitations}
                    onOpenTrace={handleOpenTrace}
                    onCitationClick={handleCitationClick}
                  />
                )}
              </div>
            ))}
          </div>

          {errorMsg && (
            <div
              role="alert"
              className="mx-auto mt-6 flex max-w-[720px] flex-wrap items-center justify-between gap-3 rounded-btn border border-pale-silver bg-light-ash px-4 py-3 text-[13.5px] text-carbon"
            >
              <span className="min-w-0 flex-1 break-words">{errorMsg}</span>
              {lastFailedQuery && !isStreaming && (
                <button
                  type="button"
                  onClick={() => handleSend(lastFailedQuery)}
                  className="btn-secondary px-4 text-[13px]"
                >
                  Retry
                </button>
              )}
            </div>
          )}
        </div>

        <div className="border-t border-cloud-gray bg-white px-5 py-3.5 sm:px-10">
          <div className="mx-auto max-w-[720px]">
            <form
              onSubmit={(e) => {
                e.preventDefault();
                handleSend();
              }}
              noValidate
              className="flex items-center gap-2 rounded-btn border border-pale-silver bg-white px-3 py-1.5 transition-colors duration-330 ease-tesla focus-within:border-carbon"
            >
              <label htmlFor="followup-query" className="sr-only">
                Ask a follow-up question
              </label>
              <input
                id="followup-query"
                type="text"
                value={input}
                onChange={(e) => {
                  setInput(e.target.value);
                  if (validationMsg) setValidationMsg(null);
                }}
                placeholder="Ask a follow-up question..."
                aria-invalid={Boolean(validationMsg)}
                aria-describedby={validationMsg ? "followup-query-error" : undefined}
                className="input-field flex-1 bg-transparent py-1.5 text-[16px] text-carbon focus:outline-none sm:text-[14px]"
                disabled={isStreaming}
                maxLength={MAX_QUERY_LEN}
              />
              {isStreaming ? (
                <button
                  type="button"
                  onClick={handleStop}
                  className="btn-secondary flex items-center gap-1.5 px-4"
                  aria-label="Stop generation"
                >
                  <Square className="h-3.5 w-3.5" aria-hidden="true" />
                  Stop
                </button>
              ) : (
                <button type="submit" className="btn-primary flex items-center gap-1.5 px-5">
                  Ask
                  <ArrowUp className="h-4 w-4" aria-hidden="true" />
                </button>
              )}
            </form>

            {(validationMsg || input.length > 1000) && (
              <div className="mt-1.5 flex items-center justify-between gap-2 text-[12px]">
                {validationMsg ? (
                  <span id="followup-query-error" role="alert" className="text-carbon">
                    {validationMsg}
                  </span>
                ) : (
                  <span />
                )}
                {input.length > 1000 && (
                  <span className="tabular-data font-mono text-pewter">
                    {input.length}/{MAX_QUERY_LEN}
                  </span>
                )}
              </div>
            )}

            <div className="mt-2 flex flex-wrap items-center justify-between gap-3 text-[12.5px] text-pewter">
              <div className="flex items-center gap-5">
                <label className="flex min-h-[36px] cursor-pointer items-center gap-2 py-1">
                  <input
                    type="checkbox"
                    checked={useCache}
                    onChange={(e) => setUseCache(e.target.checked)}
                    className="h-4 w-4 accent-electric"
                  />
                  Semantic cache
                </label>
                <button
                  type="button"
                  onClick={handleClear}
                  className="flex min-h-[36px] items-center gap-1.5 py-1 text-pewter transition-colors duration-330 ease-tesla hover:text-carbon"
                >
                  <RotateCcw className="h-3.5 w-3.5" aria-hidden="true" />
                  New conversation
                </button>
              </div>

              <button
                type="button"
                onClick={() => setInspectorOpen((prev) => !prev)}
                className="hidden min-h-[36px] items-center gap-1.5 py-1 text-pewter transition-colors duration-330 ease-tesla hover:text-carbon lg:flex"
              >
                {inspectorOpen ? (
                  <>
                    <PanelRightClose className="h-3.5 w-3.5" aria-hidden="true" />
                    Hide inspector
                  </>
                ) : (
                  <>
                    <PanelRightOpen className="h-3.5 w-3.5" aria-hidden="true" />
                    Show inspector
                  </>
                )}
              </button>

              <button
                type="button"
                onClick={() => setMobileInspectorOpen(true)}
                className="flex min-h-[40px] items-center gap-1.5 px-2 text-carbon lg:hidden"
              >
                <PanelRightOpen className="h-4 w-4" aria-hidden="true" />
                Inspector
              </button>
            </div>
          </div>
        </div>
      </div>

      {inspectorOpen && (
        <div className="hidden w-[400px] shrink-0 border-l border-cloud-gray lg:block xl:w-[432px]">
          <Suspense
            fallback={
              <div className="p-6 text-[13px] text-pewter">Loading trace inspector...</div>
            }
          >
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
          </Suspense>
        </div>
      )}

      {mobileInspectorOpen && (
        <div
          role="dialog"
          aria-modal="true"
          aria-label="Execution trace and retrieved evidence"
          className="fixed inset-0 z-50 flex justify-end bg-scrim lg:hidden"
          onClick={(e) => {
            if (e.target === e.currentTarget) setMobileInspectorOpen(false);
          }}
        >
          <div className="h-full w-full max-w-md bg-white">
            <Suspense
              fallback={
                <div className="p-6 text-[13px] text-pewter">Loading trace inspector...</div>
              }
            >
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
                autoFocusClose
              />
            </Suspense>
          </div>
        </div>
      )}
    </main>
  );
}
