import { Loader2, Square } from "lucide-react";
import { useEffect, useRef, useState } from "react";
import { MarkdownRenderer } from "../components/MarkdownRenderer";
import { runCompare } from "../lib/api";
import { COMPARE_SAMPLE_PROMPTS } from "../lib/samplePrompts";
import type { CompareResponse } from "../lib/types";

const MAX_QUERY_LEN = 1200;

const ARCHITECTURE_DIFF = [
  {
    dimension: "PDF parsing",
    naive: "Raw pypdf text extraction; two-column reading order and tables are flattened",
    advanced: "Docling DocLayNet + TableFormer preserving 499 intact Markdown tables",
  },
  {
    dimension: "Chunking",
    naive: "Fixed 800-character windows with 100-character overlap across section boundaries",
    advanced: "Section-aware chunks with paper, section, and table-caption contextual prefix",
  },
  {
    dimension: "Retrieval",
    naive: "Single dense vector lookup (top 5) without metadata filters",
    advanced: "Balanced cross-paper fan-out with Dense + BM25 RRF and Jina Reranker v2",
  },
  {
    dimension: "Verification",
    naive: "Single-pass LLM generation with no sufficiency check",
    advanced: "LangGraph Evidence Grader with max 1 self-corrective retry and strict abstention",
  },
];

// Preserve the latest comparison across tab switches within the current session
let cachedCompareState: { query: string; result: CompareResponse } | null = null;

export function ComparePage() {
  const [query, setQuery] = useState(() => cachedCompareState?.query ?? "");
  const [loading, setLoading] = useState(false);
  const [result, setResult] = useState<CompareResponse | null>(
    () => cachedCompareState?.result ?? null
  );
  const [error, setError] = useState<string | null>(null);
  const [validationMsg, setValidationMsg] = useState<string | null>(null);

  const abortRef = useRef<AbortController | null>(null);

  useEffect(() => {
    return () => {
      abortRef.current?.abort();
    };
  }, []);

  const handleCancel = () => {
    abortRef.current?.abort();
    abortRef.current = null;
    setLoading(false);
  };

  const handleRun = async (overrideQuery?: string) => {
    const q = (overrideQuery ?? query).trim();
    if (loading) return;

    if (q.length < 2) {
      setValidationMsg("Enter at least 2 characters to compare both pipelines.");
      return;
    }
    if (q.length > MAX_QUERY_LEN) {
      setValidationMsg(`Queries must be ${MAX_QUERY_LEN} characters or fewer.`);
      return;
    }

    setValidationMsg(null);
    setQuery(q);
    setLoading(true);
    setError(null);

    const controller = new AbortController();
    abortRef.current = controller;

    try {
      const data = await runCompare(q, false, controller.signal);
      cachedCompareState = { query: q, result: data };
      setResult(data);
    } catch (err) {
      if ((err as Error).name !== "AbortError") {
        setError(
          (err as Error).message ||
            "Unable to complete comparison. Confirm the FastAPI backend is running."
        );
      }
    } finally {
      setLoading(false);
      abortRef.current = null;
    }
  };

  const naivePaperIds = result
    ? Array.from(new Set(result.naive.citations.map((c) => c.arxiv_id)))
    : [];
  const advancedPaperIds = result
    ? Array.from(new Set(result.advanced.citations.map((c) => c.arxiv_id)))
    : [];

  return (
    <main id="main-content" className="bg-white">
      {/* Header & Query input */}
      <section className="mx-auto max-w-[1383px] px-5 pb-12 pt-12 sm:px-8 sm:pt-16">
        <div className="max-w-[780px]">
          <h1 className="font-display text-[28px] font-medium leading-[1.2] text-carbon sm:text-[40px]">
            Naive Baseline vs ArXivMind
          </h1>
          <p className="mt-3 max-w-[64ch] text-[15px] leading-relaxed text-pewter">
            Run the exact same question in parallel against fixed pypdf chunks and LangGraph
            Corrective RAG to compare table fidelity, cross-paper synthesis, and hallucination
            guardrails.
          </p>

          <form
            onSubmit={(e) => {
              e.preventDefault();
              handleRun();
            }}
            noValidate
            className="mt-8 flex flex-col gap-2.5 sm:flex-row"
          >
            <label htmlFor="compare-query" className="sr-only">
              Enter a question to compare Naive RAG against ArXivMind
            </label>
            <input
              id="compare-query"
              type="text"
              value={query}
              onChange={(e) => {
                setQuery(e.target.value);
                if (validationMsg) setValidationMsg(null);
              }}
              placeholder="Enter a table-numeric, cross-paper, or out-of-corpus trap query..."
              aria-invalid={Boolean(validationMsg)}
              aria-describedby={validationMsg ? "compare-query-error" : undefined}
              className="input-field min-h-[44px] flex-1 rounded-btn border border-pale-silver bg-white px-4 py-2 text-[16px] text-carbon transition-colors duration-330 ease-tesla focus:border-carbon focus:outline-none sm:text-[14px]"
              disabled={loading}
              maxLength={MAX_QUERY_LEN}
            />
            {loading ? (
              <button
                type="button"
                onClick={handleCancel}
                className="btn-secondary flex items-center justify-center gap-2 px-6 sm:w-[200px]"
              >
                <Square className="h-3.5 w-3.5" aria-hidden="true" />
                Cancel
              </button>
            ) : (
              <button
                type="submit"
                className="btn-primary flex items-center justify-center gap-2 px-6 sm:w-[200px]"
              >
                Compare
              </button>
            )}
          </form>

          {validationMsg && (
            <p id="compare-query-error" role="alert" className="mt-2.5 text-[13px] text-carbon">
              {validationMsg}
            </p>
          )}

          {loading && (
            <div
              role="status"
              aria-live="polite"
              className="mt-4 flex items-center gap-2.5 rounded-btn bg-light-ash px-4 py-3 text-[13.5px] text-graphite"
            >
              <Loader2 className="h-4 w-4 animate-spin text-carbon" aria-hidden="true" />
              Running Naive RAG and ArXivMind Corrective RAG in parallel (typically 8–25s on free
              tier)...
            </div>
          )}

          {error && (
            <div
              role="alert"
              className="mt-4 flex flex-wrap items-center justify-between gap-3 rounded-btn border border-pale-silver bg-light-ash px-4 py-3 text-[13.5px] text-carbon"
            >
              <span className="min-w-0 flex-1 break-words">{error}</span>
              <button
                type="button"
                onClick={() => handleRun(query)}
                className="btn-secondary px-4 text-[13px]"
              >
                Retry
              </button>
            </div>
          )}
        </div>

        {/* 3 open hairline presets */}
        <div className="mt-10 grid grid-cols-1 gap-x-8 gap-y-2 sm:grid-cols-3">
          {COMPARE_SAMPLE_PROMPTS.map((sp) => (
            <button
              key={sp.id}
              type="button"
              onClick={() => handleRun(sp.query)}
              disabled={loading}
              className="group min-h-[56px] min-w-0 border-t border-cloud-gray px-2 py-4 text-left transition-colors duration-330 ease-tesla hover:bg-light-ash disabled:opacity-50"
            >
              <div className="text-[12.5px] text-pewter">{sp.category}</div>
              <div className="mt-1 break-words text-[15px] font-medium text-carbon transition-colors duration-330 ease-tesla group-hover:text-electric">
                {sp.title}
              </div>
            </button>
          ))}
        </div>
      </section>

      {/* Results OR Architectural Spec Sheet */}
      {result ? (
        <section className="border-t border-cloud-gray">
          <div className="mx-auto grid max-w-[1383px] grid-cols-1 lg:grid-cols-2">
            {/* Left column: Stage 1 Naive Baseline */}
            <div className="flex min-w-0 flex-col bg-light-ash px-5 py-10 sm:px-8 lg:pr-10">
              <div className="flex items-start justify-between gap-4 border-b border-pale-silver/70 pb-5">
                <div className="min-w-0">
                  <div className="text-[12.5px] text-pewter">Stage 1 baseline</div>
                  <h2 className="mt-1 text-[18px] font-medium text-carbon">
                    Naive RAG (pypdf + Dense top-5)
                  </h2>
                </div>
                <div className="tabular-data shrink-0 text-right font-mono text-[12.5px] text-pewter">
                  <div className="text-carbon">
                    {(result.naive.total_latency_ms / 1000).toFixed(2)}s
                  </div>
                  <div>{result.naive.citations.length} chunks</div>
                </div>
              </div>

              <div className="mt-6 min-w-0 flex-1">
                <MarkdownRenderer content={result.naive.answer} />
              </div>

              <div className="mt-8 border-t border-pale-silver/70 pt-4">
                <div className="text-[12px] text-pewter">Retrieved sources</div>
                {naivePaperIds.length === 0 ? (
                  <p className="mt-1.5 text-[13px] text-pewter">No chunks retrieved.</p>
                ) : (
                  <div className="mt-2 flex flex-wrap gap-x-4 gap-y-1.5">
                    {naivePaperIds.map((aid) => (
                      <a
                        key={aid}
                        href={`https://arxiv.org/abs/${aid}`}
                        target="_blank"
                        rel="noreferrer"
                        className="text-link touch-target inline-flex items-center font-mono text-[12.5px]"
                      >
                        arXiv:{aid}
                      </a>
                    ))}
                  </div>
                )}
              </div>
            </div>

            {/* Right column: Stage 4 ArXivMind */}
            <div className="flex min-w-0 flex-col bg-white px-5 py-10 sm:px-8 lg:border-l lg:border-l-cloud-gray lg:pl-10">
              <div className="flex items-start justify-between gap-4 border-b border-cloud-gray pb-5">
                <div className="min-w-0">
                  <div className="text-[12.5px] font-medium text-electric">
                    Stage 4 corrective RAG
                  </div>
                  <h2 className="mt-1 text-[18px] font-medium text-carbon">
                    ArXivMind (Docling + Hybrid + Rerank)
                  </h2>
                </div>
                <div className="tabular-data shrink-0 text-right font-mono text-[12.5px] text-pewter">
                  <div className="font-medium text-carbon">
                    {(result.advanced.total_latency_ms / 1000).toFixed(2)}s
                  </div>
                  <div>{result.advanced.verdict}</div>
                </div>
              </div>

              <div className="mt-6 min-w-0 flex-1">
                <MarkdownRenderer content={result.advanced.answer} />
              </div>

              <div className="mt-8 space-y-5 border-t border-cloud-gray pt-4">
                <div>
                  <div className="text-[12px] text-pewter">
                    LangGraph execution ({result.advanced.trace.length} steps)
                  </div>
                  <ol className="mt-2 flex flex-wrap gap-2">
                    {result.advanced.trace.map((step, idx) => (
                      <li
                        key={`${step.node}-${idx}`}
                        title={step.summary}
                        className="rounded-btn bg-light-ash px-2.5 py-1 font-mono text-[11.5px] text-graphite"
                      >
                        {idx + 1}. {step.node} ({step.duration_ms.toFixed(0)}ms)
                      </li>
                    ))}
                  </ol>
                </div>

                <div>
                  <div className="text-[12px] text-pewter">Verified sources</div>
                  {advancedPaperIds.length === 0 ? (
                    <p className="mt-1.5 text-[13px] text-pewter">
                      No matching corpus sources (strict abstention active).
                    </p>
                  ) : (
                    <div className="mt-2 flex flex-wrap gap-x-4 gap-y-1.5">
                      {advancedPaperIds.map((aid) => (
                        <a
                          key={aid}
                          href={`https://arxiv.org/abs/${aid}`}
                          target="_blank"
                          rel="noreferrer"
                          className="text-link touch-target inline-flex items-center font-mono text-[12.5px] text-carbon"
                        >
                          arXiv:{aid}
                        </a>
                      ))}
                    </div>
                  )}
                </div>
              </div>
            </div>
          </div>
        </section>
      ) : (
        <section className="safe-footer border-t border-cloud-gray bg-light-ash pt-14 sm:pt-16">
          <div className="mx-auto max-w-[1383px] px-5 sm:px-8">
            <h2 className="text-[17px] font-medium text-carbon">What changes between pipelines</h2>

            {/* Mobile stacked specification view (<md) — zero horizontal table scrolling */}
            <div className="mt-6 space-y-3 md:hidden">
              {ARCHITECTURE_DIFF.map((row) => (
                <dl key={row.dimension} className="rounded-btn bg-white p-4 text-[13.5px]">
                  <dt className="font-medium text-carbon">{row.dimension}</dt>
                  <dd className="mt-2.5 border-t border-cloud-gray pt-2.5">
                    <span className="block text-[12px] text-pewter">Stage 1: Naive Baseline</span>
                    <span className="mt-0.5 block text-pewter">{row.naive}</span>
                  </dd>
                  <dd className="mt-2.5 border-t border-cloud-gray pt-2.5">
                    <span className="block text-[12px] font-medium text-electric">
                      Stage 4: ArXivMind
                    </span>
                    <span className="mt-0.5 block text-graphite">{row.advanced}</span>
                  </dd>
                </dl>
              ))}
            </div>

            {/* Desktop & tablet 3-column table (md+) */}
            <div className="mt-6 hidden overflow-x-auto bg-white md:block">
              <table className="w-full text-left text-[13.5px]">
                <thead>
                  <tr className="border-b border-pale-silver text-carbon">
                    <th className="px-5 py-3.5 font-medium">Component</th>
                    <th className="px-5 py-3.5 font-medium">Stage 1: Naive Baseline</th>
                    <th className="px-5 py-3.5 font-medium">Stage 4: ArXivMind</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-cloud-gray">
                  {ARCHITECTURE_DIFF.map((row) => (
                    <tr key={row.dimension}>
                      <td className="px-5 py-4 font-medium text-carbon">{row.dimension}</td>
                      <td className="px-5 py-4 text-pewter">{row.naive}</td>
                      <td className="px-5 py-4 text-graphite">{row.advanced}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </div>
        </section>
      )}
    </main>
  );
}

export default ComparePage;
