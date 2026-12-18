import { BookOpen, Clock, ExternalLink, FileSpreadsheet, Layers, X } from "lucide-react";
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
}

const NODE_LABELS: Record<string, string> = {
  rewrite_history: "History Rewrite",
  check_cache: "2-Tier Semantic Cache",
  route_and_plan: "45-Paper Router & Plan",
  retrieve_and_rerank: "Hybrid RRF + Jina Rerank",
  grade_evidence: "Corrective Grader",
  refine_query: "Self-Corrective Retry",
  synthesize_cited: "Grounded Synthesis",
  update_cache: "Cache Write",
  abstain: "Safe Abstention",
  out_of_scope: "Out-of-Scope Refusal",
};

export function InspectorPanel({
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
}: InspectorPanelProps) {
  return (
    <aside className="flex h-full flex-col bg-light-ash">
      {/* Header tabs */}
      <div className="flex items-center justify-between border-b border-cloud-gray px-4 py-3">
        <div className="flex items-center gap-1">
          <button
            type="button"
            onClick={() => onTabChange("trace")}
            className={`rounded-btn px-3 py-1.5 text-[13px] font-medium transition-colors duration-330 ease-tesla ${
              activeTab === "trace" ? "bg-white text-carbon" : "text-pewter hover:text-carbon"
            }`}
          >
            Trace ({trace.length})
          </button>
          <button
            type="button"
            onClick={() => onTabChange("citations")}
            className={`rounded-btn px-3 py-1.5 text-[13px] font-medium transition-colors duration-330 ease-tesla ${
              activeTab === "citations" ? "bg-white text-carbon" : "text-pewter hover:text-carbon"
            }`}
          >
            Citations ({citations.length})
          </button>
        </div>
        {onCloseMobile && (
          <button
            type="button"
            onClick={onCloseMobile}
            className="rounded-btn p-1.5 text-pewter hover:bg-white hover:text-carbon lg:hidden"
            aria-label="Close inspector"
          >
            <X className="h-4 w-4" />
          </button>
        )}
      </div>

      {/* Summary strip */}
      {(route || totalLatencyMs !== undefined || isStreaming) && (
        <div className="grid grid-cols-2 gap-2 border-b border-cloud-gray px-4 py-3 text-[12px]">
          <div className="rounded-btn bg-white px-2.5 py-2">
            <div className="text-silver-fog">Route / Verdict</div>
            <div className="mt-0.5 font-mono font-medium text-carbon">
              {route || (isStreaming ? "running..." : "—")} / {verdict || "—"}
            </div>
          </div>
          <div className="rounded-btn bg-white px-2.5 py-2">
            <div className="text-silver-fog">Latency / Cache</div>
            <div className="mt-0.5 font-mono font-medium text-carbon">
              {totalLatencyMs !== undefined ? `${(totalLatencyMs / 1000).toFixed(2)}s` : isStreaming ? "..." : "—"}{" "}
              {cacheHit && cacheHit !== "none" ? (
                <span className="text-electric">· {cacheHit} hit</span>
              ) : (
                <span className="text-pewter">· live</span>
              )}
            </div>
          </div>
          {modelUsed && (
            <div className="col-span-2 rounded-btn bg-white px-2.5 py-1.5 font-mono text-[11.5px] text-pewter">
              Model: <span className="text-carbon">{modelUsed}</span>
            </div>
          )}
        </div>
      )}

      {/* Body */}
      <div className="flex-1 overflow-y-auto px-4 py-4">
        {activeTab === "trace" ? (
          trace.length === 0 ? (
            <div className="flex h-40 flex-col items-center justify-center text-center text-[13px] text-silver-fog">
              <Layers className="mb-2 h-5 w-5" />
              Ask a question to inspect the live LangGraph Corrective RAG execution trace.
            </div>
          ) : (
            <ol className="space-y-2.5">
              {trace.map((step, i) => (
                <li key={`${step.node}-${i}`} className="rounded-btn bg-white p-3">
                  <div className="flex items-center justify-between gap-2">
                    <span className="text-[13px] font-medium text-carbon">
                      {i + 1}. {NODE_LABELS[step.node] || step.node}
                    </span>
                    <span className="flex items-center gap-1 font-mono text-[11.5px] text-pewter">
                      <Clock className="h-3 w-3" />
                      {step.duration_ms.toFixed(0)}ms
                    </span>
                  </div>
                  <p className="mt-1 text-[12.5px] text-graphite">{step.summary}</p>
                  <div className="mt-1.5 flex items-center gap-2 font-mono text-[11px] text-silver-fog">
                    <span>status: {step.status}</span>
                    {step.status === "retry" && <span className="text-electric">self-correction</span>}
                    {step.status === "abstain" && <span className="text-carbon">guardrail active</span>}
                  </div>
                </li>
              ))}
            </ol>
          )
        ) : citations.length === 0 ? (
          <div className="flex h-40 flex-col items-center justify-center text-center text-[13px] text-silver-fog">
            <BookOpen className="mb-2 h-5 w-5" />
            Retrieved evidence chunks and tables will appear here with direct arXiv PDF links.
          </div>
        ) : (
          <div className="space-y-3">
            {selectedArxivId && (
              <div className="flex items-center justify-between rounded-btn bg-white px-3 py-2 text-[12px]">
                <span className="text-pewter">
                  Filtered by <span className="font-mono font-medium text-electric">arXiv:{selectedArxivId}</span>
                </span>
                <button
                  type="button"
                  onClick={() => onSelectArxivId(null)}
                  className="text-carbon underline-offset-2 hover:underline"
                >
                  Show all ({citations.length})
                </button>
              </div>
            )}

            {citations
              .filter((c) => !selectedArxivId || c.arxiv_id === selectedArxivId)
              .map((cit) => {
                const pageLabel =
                  cit.page_start === cit.page_end
                    ? `p.${cit.page_start}`
                    : `pp.${cit.page_start}-${cit.page_end}`;
                return (
                  <article
                    key={`${cit.arxiv_id}-${cit.index}`}
                    className={`rounded-btn bg-white p-3.5 transition-colors duration-330 ease-tesla ${
                      selectedArxivId === cit.arxiv_id ? "ring-1 ring-electric" : ""
                    }`}
                  >
                    <div className="flex items-start justify-between gap-2">
                      <div>
                        <div className="text-[13.5px] font-medium text-carbon">
                          {cit.short_name} ({cit.year})
                        </div>
                        <div className="mt-0.5 flex flex-wrap items-center gap-1.5 font-mono text-[11.5px] text-pewter">
                          <span>arXiv:{cit.arxiv_id}</span>
                          <span>·</span>
                          <span>{pageLabel}</span>
                          <span>·</span>
                          <span>score {cit.score.toFixed(3)}</span>
                        </div>
                      </div>
                      <a
                        href={`${cit.pdf_url}#page=${cit.page_start}`}
                        target="_blank"
                        rel="noreferrer"
                        className="flex shrink-0 items-center gap-1 rounded-btn bg-light-ash px-2 py-1 text-[12px] font-medium text-electric transition-colors duration-330 ease-tesla hover:bg-electric hover:text-white"
                      >
                        PDF
                        <ExternalLink className="h-3 w-3" />
                      </a>
                    </div>

                    <div className="mt-2 flex items-center gap-1.5 text-[11.5px] text-pewter">
                      {cit.chunk_type === "table" && <FileSpreadsheet className="h-3.5 w-3.5 text-electric" />}
                      <span>
                        {cit.section} ({cit.chunk_type})
                      </span>
                    </div>

                    {cit.table_caption && (
                      <p className="mt-1.5 text-[12px] text-pewter">{cit.table_caption}</p>
                    )}

                    <div className="mt-2.5 max-h-60 overflow-y-auto rounded-btn bg-light-ash p-2.5 text-[12.5px]">
                      <MarkdownRenderer content={cit.snippet} />
                    </div>
                  </article>
                );
              })}
          </div>
        )}
      </div>
    </aside>
  );
}
