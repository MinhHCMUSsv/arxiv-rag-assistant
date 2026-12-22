import { X } from "lucide-react";
import { type KeyboardEvent, memo, useEffect, useRef } from "react";
import type { Citation, TraceStep } from "../lib/types";
import { MarkdownRenderer } from "./MarkdownRenderer";

interface InspectorPanelProps {
  activeTab: "trace" | "citations";
  onTabChange: (tab: "trace" | "citations") => void;
  trace: TraceStep[];
  citations: Citation[];
  selectedArxivId: string | null;
  onSelectArxivId: (id: string | null) => void;
  route?: string;
  verdict?: string;
  cacheHit?: "none" | "L1" | "L2";
  totalLatencyMs?: number;
  modelUsed?: string;
  isStreaming?: boolean;
  onCloseMobile?: () => void;
  autoFocusClose?: boolean;
}

const NODE_LABELS: Record<string, string> = {
  rewrite_history: "History rewrite",
  check_cache: "Semantic cache lookup",
  route_and_plan: "Paper routing and plan",
  retrieve_and_rerank: "Hybrid retrieval and rerank",
  grade_evidence: "Evidence grading",
  refine_query: "Self-corrective retry",
  synthesize_cited: "Cited synthesis",
  update_cache: "Cache write",
  abstain: "Strict abstention",
  out_of_scope: "Out-of-scope refusal",
};

const ROUTE_LABELS: Record<string, string> = {
  single_paper: "Single paper",
  cross_paper: "Cross-paper",
  general_corpus: "Corpus-wide",
  out_of_scope: "Out of scope",
};

const VERDICT_LABELS: Record<string, string> = {
  sufficient: "Evidence sufficient",
  partial: "Partial evidence",
  insufficient: "Insufficient evidence",
  out_of_scope: "Out of scope",
};

export const InspectorPanel = memo(function InspectorPanel({
  activeTab,
  onTabChange,
  trace,
  citations,
  selectedArxivId,
  onSelectArxivId,
  route,
  verdict,
  cacheHit,
  totalLatencyMs,
  modelUsed,
  isStreaming,
  onCloseMobile,
  autoFocusClose = false,
}: InspectorPanelProps) {
  const maxStepMs = Math.max(...trace.map((s) => s.duration_ms), 1);
  const closeBtnRef = useRef<HTMLButtonElement | null>(null);
  const traceTabRef = useRef<HTMLButtonElement | null>(null);
  const citationsTabRef = useRef<HTMLButtonElement | null>(null);

  useEffect(() => {
    if (autoFocusClose && closeBtnRef.current) {
      closeBtnRef.current.focus();
    }
  }, [autoFocusClose]);

  const handleTabKeyDown = (e: KeyboardEvent<HTMLButtonElement>) => {
    if (e.key === "ArrowRight" || e.key === "ArrowLeft" || e.key === "Home" || e.key === "End") {
      e.preventDefault();
      const next =
        e.key === "Home"
          ? "trace"
          : e.key === "End"
            ? "citations"
            : activeTab === "trace"
              ? "citations"
              : "trace";
      onTabChange(next);
      if (next === "trace") {
        traceTabRef.current?.focus();
      } else {
        citationsTabRef.current?.focus();
      }
    }
  };

  return (
    <aside
      aria-label="Execution trace and retrieved evidence"
      className="flex h-full min-w-0 flex-col bg-white"
    >
      {/* WAI-ARIA underline tabs */}
      <div className="flex items-center justify-between border-b border-cloud-gray px-6">
        <div className="flex items-center gap-6" role="tablist" aria-label="Inspector views">
          <button
            ref={traceTabRef}
            id="inspector-tab-trace"
            type="button"
            role="tab"
            aria-selected={activeTab === "trace"}
            aria-controls="inspector-panel-trace"
            tabIndex={activeTab === "trace" ? 0 : -1}
            onClick={() => onTabChange("trace")}
            onKeyDown={handleTabKeyDown}
            className={`relative min-h-[44px] py-3 text-[14px] font-medium transition-colors duration-330 ease-tesla ${
              activeTab === "trace" ? "text-carbon" : "text-pewter hover:text-carbon"
            }`}
          >
            Execution trace
            {trace.length > 0 && (
              <span className="ml-1.5 font-mono text-[12px] font-normal text-pewter">
                {trace.length}
              </span>
            )}
            {activeTab === "trace" && (
              <span
                aria-hidden="true"
                className="absolute bottom-0 left-0 right-0 h-[2px] bg-carbon"
              />
            )}
          </button>

          <button
            ref={citationsTabRef}
            id="inspector-tab-citations"
            type="button"
            role="tab"
            aria-selected={activeTab === "citations"}
            aria-controls="inspector-panel-citations"
            tabIndex={activeTab === "citations" ? 0 : -1}
            onClick={() => onTabChange("citations")}
            onKeyDown={handleTabKeyDown}
            className={`relative min-h-[44px] py-3 text-[14px] font-medium transition-colors duration-330 ease-tesla ${
              activeTab === "citations" ? "text-carbon" : "text-pewter hover:text-carbon"
            }`}
          >
            Evidence
            {citations.length > 0 && (
              <span className="ml-1.5 font-mono text-[12px] font-normal text-pewter">
                {citations.length}
              </span>
            )}
            {activeTab === "citations" && (
              <span
                aria-hidden="true"
                className="absolute bottom-0 left-0 right-0 h-[2px] bg-carbon"
              />
            )}
          </button>
        </div>

        {onCloseMobile && (
          <button
            ref={closeBtnRef}
            type="button"
            onClick={onCloseMobile}
            className="flex min-h-[44px] min-w-[44px] items-center justify-center rounded-btn text-pewter transition-colors duration-330 ease-tesla hover:bg-light-ash hover:text-carbon lg:hidden"
            aria-label="Close inspector"
          >
            <X className="h-4 w-4" aria-hidden="true" />
          </button>
        )}
      </div>

      {/* Metadata specification grid (all labels Pewter 6.50:1 AA) */}
      {(route || totalLatencyMs !== undefined || isStreaming) && (
        <dl className="grid grid-cols-2 gap-x-6 gap-y-3 border-b border-cloud-gray px-6 py-4 text-[13px]">
          <div className="min-w-0">
            <dt className="text-[12px] text-pewter">Route</dt>
            <dd className="mt-0.5 truncate font-medium text-carbon">
              {route ? ROUTE_LABELS[route] || route : isStreaming ? "Routing" : "—"}
            </dd>
          </div>
          <div className="min-w-0">
            <dt className="text-[12px] text-pewter">Grader verdict</dt>
            <dd className="mt-0.5 truncate font-medium text-carbon">
              {verdict ? VERDICT_LABELS[verdict] || verdict : isStreaming ? "Evaluating" : "—"}
            </dd>
          </div>
          <div className="min-w-0">
            <dt className="text-[12px] text-pewter">Total latency</dt>
            <dd className="tabular-data mt-0.5 font-mono text-[13px] font-medium text-carbon">
              {totalLatencyMs !== undefined
                ? `${(totalLatencyMs / 1000).toFixed(2)}s`
                : isStreaming
                  ? "Running"
                  : "—"}
            </dd>
          </div>
          <div className="min-w-0">
            <dt className="text-[12px] text-pewter">Cache status</dt>
            <dd className="mt-0.5 truncate font-medium text-carbon">
              {cacheHit && cacheHit !== "none" ? (
                <span className="text-electric">{cacheHit} cache hit</span>
              ) : (
                "Live retrieval"
              )}
            </dd>
          </div>
          {modelUsed && (
            <div className="col-span-2 min-w-0 border-t border-cloud-gray pt-2.5 text-[12px] text-pewter">
              <dt className="inline">Model </dt>
              <dd className="ml-1 inline break-all font-mono text-carbon">{modelUsed}</dd>
            </div>
          )}
        </dl>
      )}

      {/* Scrollable rail tabpanel */}
      <div
        id={activeTab === "trace" ? "inspector-panel-trace" : "inspector-panel-citations"}
        role="tabpanel"
        aria-labelledby={
          activeTab === "trace" ? "inspector-tab-trace" : "inspector-tab-citations"
        }
        className="flex-1 overflow-y-auto px-6 py-5"
      >
        {activeTab === "trace" ? (
          trace.length === 0 ? (
            <div className="py-12 text-[13.5px] leading-relaxed text-pewter">
              Run any query to observe each LangGraph stage in real time — from semantic cache lookup
              and paper routing to cross-encoder reranking and evidence grading.
            </div>
          ) : (
            <ol className="space-y-5">
              {trace.map((step, idx) => {
                const scaleRatio = Math.max(0.04, Math.min(1, step.duration_ms / maxStepMs));
                const isHighlight = step.status === "retry" || step.status === "abstain";
                return (
                  <li key={`${step.node}-${idx}`} className="relative min-w-0 pl-6">
                    {idx < trace.length - 1 && (
                      <span
                        aria-hidden="true"
                        className="absolute bottom-[-22px] left-[7px] top-5 w-px bg-cloud-gray"
                      />
                    )}
                    <span
                      aria-hidden="true"
                      className={`absolute left-0 top-1 flex h-[15px] w-[15px] items-center justify-center rounded-full text-[10px] font-medium ${
                        isHighlight
                          ? "bg-electric text-white"
                          : "bg-light-ash text-carbon"
                      }`}
                    >
                      {idx + 1}
                    </span>

                    <div className="flex items-baseline justify-between gap-3">
                      <span className="min-w-0 break-words text-[13.5px] font-medium text-carbon">
                        {NODE_LABELS[step.node] || step.node}
                      </span>
                      <span className="tabular-data shrink-0 font-mono text-[12px] text-pewter">
                        {step.duration_ms.toFixed(0)} ms
                      </span>
                    </div>

                    <p className="mt-1 break-words text-[13px] leading-relaxed text-pewter">
                      {step.summary}
                    </p>

                    <div className="mt-2 h-[2px] w-full overflow-hidden bg-cloud-gray" aria-hidden="true">
                      <div
                        className={`h-full w-full origin-left transition-transform duration-330 ease-tesla ${
                          isHighlight ? "bg-electric" : "bg-carbon"
                        }`}
                        style={{ transform: `scaleX(${scaleRatio})` }}
                      />
                    </div>
                  </li>
                );
              })}
            </ol>
          )
        ) : citations.length === 0 ? (
          <div className="py-12 text-[13.5px] leading-relaxed text-pewter">
            Retrieved paper excerpts and Markdown benchmark tables will appear here with direct
            page links to the source arXiv PDFs.
          </div>
        ) : (
          <div>
            {selectedArxivId && (
              <div className="mb-4 flex items-center justify-between gap-3 border-b border-cloud-gray pb-3 text-[13px]">
                <span className="min-w-0 truncate text-pewter">
                  Filtered to{" "}
                  <span className="font-mono font-medium text-carbon">arXiv:{selectedArxivId}</span>
                </span>
                <button
                  type="button"
                  onClick={() => onSelectArxivId(null)}
                  className="text-link shrink-0 py-1"
                >
                  Show all ({citations.length})
                </button>
              </div>
            )}

            <div className="divide-y divide-cloud-gray">
              {citations
                .filter((c) => !selectedArxivId || c.arxiv_id === selectedArxivId)
                .map((cit) => {
                  const pageLabel =
                    cit.page_start === cit.page_end
                      ? `p. ${cit.page_start}`
                      : `pp. ${cit.page_start}–${cit.page_end}`;
                  const isFocused = selectedArxivId === cit.arxiv_id;
                  return (
                    <article
                      key={`${cit.arxiv_id}-${cit.index}`}
                      className={`py-5 first:pt-0 ${
                        isFocused ? "rounded-btn bg-light-ash/60 px-3.5 py-4" : ""
                      }`}
                    >
                      {isFocused && (
                        <div className="mb-1.5 text-[12px] font-medium text-electric">
                          Selected citation
                        </div>
                      )}
                      <div className="flex items-start justify-between gap-3">
                        <div className="min-w-0">
                          <h3 className="break-words text-[15px] font-medium leading-snug text-carbon">
                            {cit.short_name} ({cit.year})
                          </h3>
                          <div className="mt-1 flex flex-wrap items-center gap-x-3 gap-y-0.5 font-mono text-[12px] text-pewter">
                            <span>arXiv:{cit.arxiv_id}</span>
                            <span>{pageLabel}</span>
                            <span className="tabular-data">score {cit.score.toFixed(3)}</span>
                          </div>
                        </div>
                        <a
                          href={`${cit.pdf_url}#page=${cit.page_start}`}
                          target="_blank"
                          rel="noreferrer"
                          className="text-link shrink-0 py-1 text-[13px]"
                        >
                          Open PDF
                        </a>
                      </div>

                      <div className="mt-2 break-words text-[12.5px] text-pewter">
                        {cit.section}
                        {cit.chunk_type === "table" && (
                          <span className="ml-2 rounded-btn bg-light-ash px-1.5 py-0.5 text-[11.5px] font-medium text-carbon">
                            Table
                          </span>
                        )}
                      </div>

                      {cit.table_caption && (
                        <p className="mt-1.5 break-words text-[12.5px] text-graphite">
                          {cit.table_caption}
                        </p>
                      )}

                      <div className="mt-3 max-h-64 overflow-y-auto rounded-btn bg-light-ash p-3">
                        <MarkdownRenderer content={cit.snippet} compact />
                      </div>
                    </article>
                  );
                })}
            </div>
          </div>
        )}
      </div>
    </aside>
  );
});

export default InspectorPanel;
