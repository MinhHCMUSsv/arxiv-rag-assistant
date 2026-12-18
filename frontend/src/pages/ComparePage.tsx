import { ArrowRight, ExternalLink, Loader2 } from "lucide-react";
import { useState } from "react";
import { MarkdownRenderer } from "../components/MarkdownRenderer";
import { runCompare } from "../lib/api";
import { COMPARE_SAMPLE_PROMPTS } from "../lib/samplePrompts";
import type { CompareResponse } from "../lib/types";

export function ComparePage() {
  const [query, setQuery] = useState("");
  const [loading, setLoading] = useState(false);
  const [result, setResult] = useState<CompareResponse | null>(null);
  const [error, setError] = useState<string | null>(null);

  const handleRun = async (overrideQuery?: string) => {
    const q = (overrideQuery ?? query).trim();
    if (!q || loading) return;
    setQuery(q);
    setLoading(true);
    setError(null);
    try {
      const data = await runCompare(q, false);
      setResult(data);
    } catch (err) {
      setError((err as Error).message || "Comparison failed");
    } finally {
      setLoading(false);
    }
  };

  return (
    <main className="mx-auto max-w-[1383px] px-4 py-10 sm:px-8">
      <div className="mx-auto max-w-3xl text-center">
        <h1 className="font-display text-[32px] font-medium leading-[1.2] text-carbon sm:text-[40px]">
          Naive Baseline vs ArXivMind CRAG
        </h1>
        <p className="mt-3 text-[15px] text-pewter">
          Execute the exact same question in parallel against fixed pypdf chunks (Dense Top-5) and
          ArXivMind (Docling tables, Hybrid BM25 RRF, Jina Reranker v2, and LangGraph Evidence Grader).
        </p>

        {/* Query input */}
        <form
          onSubmit={(e) => {
            e.preventDefault();
            handleRun();
          }}
          className="mt-8 flex flex-col gap-2 sm:flex-row"
        >
          <input
            type="text"
            value={query}
            onChange={(e) => setQuery(e.target.value)}
            placeholder="Enter a cross-paper, table-numeric, or out-of-corpus trap query..."
            className="flex-1 rounded-btn border border-pale-silver bg-white px-4 py-2.5 text-[14px] text-carbon placeholder:text-silver-fog transition-colors duration-330 ease-tesla focus:border-carbon focus:outline-none"
            disabled={loading}
          />
          <button
            type="submit"
            disabled={loading || !query.trim()}
            className="btn-primary flex items-center justify-center gap-2 px-6 sm:w-[190px]"
          >
            {loading ? (
              <>
                <Loader2 className="h-4 w-4 animate-spin" />
                Running both
              </>
            ) : (
              <>
                Compare live
                <ArrowRight className="h-4 w-4" />
              </>
            )}
          </button>
        </form>

        {/* 1-click demo traps */}
        <div className="mt-5 grid grid-cols-1 gap-3 text-left sm:grid-cols-3">
          {COMPARE_SAMPLE_PROMPTS.map((sp) => (
            <button
              key={sp.id}
              type="button"
              onClick={() => handleRun(sp.query)}
              disabled={loading}
              className="rounded-card bg-light-ash p-3.5 transition-colors duration-330 ease-tesla hover:bg-cloud-gray disabled:opacity-50"
            >
              <div className="font-mono text-[11px] font-medium text-electric">{sp.tag}</div>
              <div className="mt-1 text-[14px] font-medium text-carbon">{sp.title}</div>
            </button>
          ))}
        </div>

        {error && (
          <div className="mt-5 rounded-btn border border-pale-silver bg-light-ash px-4 py-3 text-left text-[13px] text-carbon">
            {error}
          </div>
        )}
      </div>

      {/* Side-by-side comparison grid */}
      {result && (
        <div className="mt-10 grid grid-cols-1 gap-6 lg:grid-cols-2">
          {/* Left: Naive Baseline */}
          <section className="flex flex-col rounded-card bg-light-ash p-6">
            <div className="flex items-start justify-between gap-4 border-b border-pale-silver/60 pb-4">
              <div>
                <div className="font-mono text-[11.5px] text-pewter">Stage 1 · Baseline</div>
                <h2 className="mt-0.5 text-[18px] font-medium text-carbon">Naive RAG (pypdf + Dense)</h2>
              </div>
              <div className="text-right font-mono text-[12px] text-pewter">
                <div>{(result.naive.total_latency_ms / 1000).toFixed(2)}s</div>
                <div>{result.naive.citations.length} chunks</div>
              </div>
            </div>

            <div className="mt-5 flex-1 rounded-btn bg-white p-5">
              <MarkdownRenderer content={result.naive.answer} />
            </div>

            <div className="mt-4 flex flex-wrap gap-1.5">
              {Array.from(new Set(result.naive.citations.map((c) => c.arxiv_id))).map((aid) => (
                <a
                  key={aid}
                  href={`https://arxiv.org/abs/${aid}`}
                  target="_blank"
                  rel="noreferrer"
                  className="inline-flex items-center gap-1 rounded-btn bg-white px-2.5 py-1 font-mono text-[11.5px] text-pewter transition-colors duration-330 ease-tesla hover:text-carbon"
                >
                  arXiv:{aid}
                  <ExternalLink className="h-3 w-3" />
                </a>
              ))}
            </div>
          </section>

          {/* Right: Full ArXivMind Advanced CRAG */}
          <section className="flex flex-col rounded-card border border-electric/30 bg-white p-6">
            <div className="flex items-start justify-between gap-4 border-b border-cloud-gray pb-4">
              <div>
                <div className="font-mono text-[11.5px] font-medium text-electric">
                  Stage 4 · LangGraph Corrective RAG
                </div>
                <h2 className="mt-0.5 text-[18px] font-medium text-carbon">
                  ArXivMind (Docling + Hybrid + Rerank)
                </h2>
              </div>
              <div className="text-right font-mono text-[12px] text-pewter">
                <div className="font-medium text-carbon">
                  {(result.advanced.total_latency_ms / 1000).toFixed(2)}s
                </div>
                <div>
                  {result.advanced.route} · {result.advanced.verdict}
                </div>
              </div>
            </div>

            <div className="mt-5 flex-1">
              <MarkdownRenderer content={result.advanced.answer} />
            </div>

            {/* Compact execution trace strip */}
            <div className="mt-5 border-t border-cloud-gray pt-4">
              <div className="mb-2 font-mono text-[11.5px] text-pewter">
                LangGraph Trace ({result.advanced.trace.length} steps · {result.advanced.citations.length} citations)
              </div>
              <div className="flex flex-wrap gap-1.5">
                {result.advanced.trace.map((step, idx) => (
                  <span
                    key={`${step.node}-${idx}`}
                    className="rounded-btn bg-light-ash px-2 py-1 font-mono text-[11px] text-graphite"
                    title={step.summary}
                  >
                    {step.node} ({step.duration_ms.toFixed(0)}ms)
                  </span>
                ))}
              </div>
              <div className="mt-3 flex flex-wrap gap-1.5">
                {Array.from(new Set(result.advanced.citations.map((c) => c.arxiv_id))).map((aid) => (
                  <a
                    key={aid}
                    href={`https://arxiv.org/abs/${aid}`}
                    target="_blank"
                    rel="noreferrer"
                    className="inline-flex items-center gap-1 rounded-btn bg-light-ash px-2.5 py-1 font-mono text-[11.5px] font-medium text-electric transition-colors duration-330 ease-tesla hover:bg-electric hover:text-white"
                  >
                    arXiv:{aid}
                    <ExternalLink className="h-3 w-3" />
                  </a>
                ))}
              </div>
            </div>
          </section>
        </div>
      )}
    </main>
  );
}
