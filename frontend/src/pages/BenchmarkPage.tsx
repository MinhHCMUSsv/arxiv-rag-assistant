import { Search, X } from "lucide-react";
import { useCallback, useDeferredValue, useEffect, useMemo, useState } from "react";
import {
  Bar,
  BarChart,
  CartesianGrid,
  Legend,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";
import { fetchBenchmark, fetchHealth, fetchPapers } from "../lib/api";
import type { BenchmarkResponse, CorpusResponse, HealthResponse } from "../lib/types";

interface BenchmarkPageProps {
  onAskPaper?: (query: string) => void;
}

const CATEGORY_LABELS: Record<string, string> = {
  all: "All papers",
  rag_retrieval: "RAG and retrieval",
  llm_agents: "LLM agents",
  document_ai: "Document AI",
};

function fmtPct(val: number | null | undefined): string {
  if (val === null || val === undefined) return "—";
  return `${(val * 100).toFixed(1)}%`;
}

function fmtDelta(a: number | null | undefined, b: number | null | undefined): string {
  if (a === null || a === undefined || b === null || b === undefined) return "";
  const diff = (a - b) * 100;
  const sign = diff >= 0 ? "+" : "";
  return `${sign}${diff.toFixed(1)}% vs Naive`;
}

function fmtLatency(ms: number | null | undefined): string {
  if (ms === null || ms === undefined || ms <= 0) return "—";
  return `${(ms / 1000).toFixed(1)}s`;
}

export function BenchmarkPage({ onAskPaper }: BenchmarkPageProps) {
  const [benchmark, setBenchmark] = useState<BenchmarkResponse | null>(null);
  const [corpus, setCorpus] = useState<CorpusResponse | null>(null);
  const [health, setHealth] = useState<HealthResponse | null>(null);
  const [loading, setLoading] = useState(true);
  const [loadError, setLoadError] = useState<string | null>(null);
  const [category, setCategory] = useState<string>("all");
  const [tableView, setTableView] = useState<"retrieval" | "quality">("retrieval");
  const [search, setSearch] = useState("");
  const deferredSearch = useDeferredValue(search);
  const [reloadTick, setReloadTick] = useState(0);

  const triggerReload = useCallback(() => {
    setReloadTick((t) => t + 1);
  }, []);

  useEffect(() => {
    const controller = new AbortController();
    const force = reloadTick > 0;
    setLoading(true);
    setLoadError(null);

    Promise.allSettled([
      fetchBenchmark(controller.signal, { force }),
      fetchPapers(undefined, controller.signal, { force }),
      fetchHealth(controller.signal, { force }),
    ]).then(([bRes, cRes, hRes]) => {
      if (controller.signal.aborted) return;

      const failedParts: string[] = [];
      if (bRes.status === "fulfilled") {
        setBenchmark(bRes.value);
      } else {
        setBenchmark(null);
        failedParts.push("benchmark metrics");
      }

      if (cRes.status === "fulfilled") {
        setCorpus(cRes.value);
      } else {
        setCorpus(null);
        failedParts.push("45-paper corpus catalog");
      }

      if (hRes.status === "fulfilled") {
        setHealth(hRes.value);
      } else {
        setHealth(null);
      }

      if (failedParts.length > 0) {
        const firstReason =
          bRes.status === "rejected"
            ? (bRes.reason as Error)?.message
            : cRes.status === "rejected"
              ? (cRes.reason as Error)?.message
              : "";
        setLoadError(
          `Could not load ${failedParts.join(" and ")}. ${
            firstReason || "Confirm the FastAPI backend is running on port 8000."
          }`
        );
      }
      setLoading(false);
    });

    return () => controller.abort();
  }, [reloadTick]);

  const chartData = useMemo(() => {
    if (!benchmark?.stages?.length) return [];
    const shortLabels = ["Stage 1", "Stage 2", "Stage 3", "Stage 4"];
    return benchmark.stages.map((st, idx) => ({
      name: shortLabels[idx] || st.label,
      "Paper R@5": Number((((st.paper_recall_at_5 ?? st.recall_at_5) || 0) * 100).toFixed(1)),
      "Cross-Paper R@5": Number(((st.cross_paper_recall_at_5 || 0) * 100).toFixed(1)),
      "Fact Coverage": Number(((st.fact_coverage || 0) * 100).toFixed(1)),
      Abstention: Number(((st.abstention_accuracy || 0) * 100).toFixed(1)),
    }));
  }, [benchmark]);

  const filteredPapers = useMemo(() => {
    if (!corpus?.papers) return [];
    const needle = deferredSearch.trim().toLowerCase();
    return corpus.papers.filter((p) => {
      if (category !== "all" && p.category !== category) return false;
      if (!needle) return true;
      return (
        p.short_name.toLowerCase().includes(needle) ||
        p.title.toLowerCase().includes(needle) ||
        p.arxiv_id.toLowerCase().includes(needle) ||
        p.focus.toLowerCase().includes(needle)
      );
    });
  }, [corpus, category, deferredSearch]);

  const stage1 = benchmark?.stages?.[0];
  const stage4 = benchmark?.stages?.[benchmark.stages.length - 1];
  const evaluatedItems = benchmark?.sample_size ?? stage4?.evaluated_items;
  const totalDatasetItems = benchmark?.total_dataset_size ?? 80;
  const isPreviewRun = evaluatedItems !== undefined && evaluatedItems < totalDatasetItems;

  return (
    <main id="main-content" className="bg-white">
      {/* Section 1: Pure White Editorial Opening + Open KPI Strip */}
      <section className="mx-auto max-w-[1383px] px-5 pb-14 pt-12 sm:px-8 sm:pt-16">
        <div className="max-w-[740px]">
          <h1 className="font-display text-[28px] font-medium leading-[1.2] text-carbon sm:text-[40px]">
            Ablation study and corpus
          </h1>
          <p className="mt-3 max-w-[64ch] text-[15px] leading-relaxed text-pewter">
            Controlled 4-stage retrieval and generation evaluation logged to Langfuse Cloud,
            alongside all 45 curated arXiv papers indexed in Qdrant.
          </p>
        </div>

        {loadError && (
          <div
            role="alert"
            className="mt-8 flex flex-wrap items-center justify-between gap-4 rounded-btn border border-pale-silver bg-light-ash px-5 py-4 text-[13.5px] text-carbon"
          >
            <span className="min-w-0 flex-1 break-words">{loadError}</span>
            <button type="button" onClick={triggerReload} className="btn-primary px-5">
              Retry
            </button>
          </div>
        )}

        {loading ? (
          <div
            role="status"
            aria-live="polite"
            className="mt-10 border-y border-cloud-gray py-12 text-[14px] text-pewter"
          >
            Loading evaluation metrics and paper catalog...
          </div>
        ) : (
          stage4 && (
            <>
              {/* Honest evaluation scope line directly above KPIs */}
              <div className="mt-8 flex flex-wrap items-baseline justify-between gap-2 text-[13px] text-pewter">
                <span>
                  {isPreviewRun
                    ? `Stratified preview run: ${evaluatedItems} of ${totalDatasetItems} benchmark questions (5 per category; full 80-question Gold audit pending).`
                    : `Evaluated on ${evaluatedItems ?? totalDatasetItems} curated benchmark questions.`}
                </span>
                {benchmark?.corpus_version && (
                  <span className="font-mono text-[12px] text-pewter">
                    {benchmark.corpus_version}
                  </span>
                )}
              </div>

              <div className="mt-3 grid grid-cols-1 border-y border-cloud-gray sm:grid-cols-2 lg:grid-cols-5 lg:divide-x lg:divide-cloud-gray">
                {[
                  {
                    label: "Paper Recall@5",
                    value: fmtPct(stage4.paper_recall_at_5 ?? stage4.recall_at_5),
                    delta: fmtDelta(stage4.recall_at_5, stage1?.recall_at_5),
                  },
                  {
                    label: "Cross-Paper Recall@5",
                    value: fmtPct(stage4.cross_paper_recall_at_5),
                    delta: fmtDelta(
                      stage4.cross_paper_recall_at_5,
                      stage1?.cross_paper_recall_at_5
                    ),
                  },
                  {
                    label: "Verbatim Fact Coverage",
                    value: fmtPct(stage4.fact_coverage),
                    delta: fmtDelta(stage4.fact_coverage, stage1?.fact_coverage),
                  },
                  {
                    label: "Citation Precision",
                    value: fmtPct(stage4.citation_precision),
                    delta:
                      stage4.citation_precision === 1
                        ? "100% matched to context"
                        : fmtDelta(stage4.citation_precision, stage1?.citation_precision),
                  },
                  {
                    label: isPreviewRun ? "Trap Abstention (n=5)" : "Trap Abstention",
                    value: fmtPct(stage4.abstention_accuracy),
                    delta: fmtDelta(stage4.abstention_accuracy, stage1?.abstention_accuracy),
                    accent: true,
                  },
                ].map((kpi, idx) => (
                  <div
                    key={kpi.label}
                    className={`min-w-0 py-6 ${
                      idx > 0 ? "border-t border-cloud-gray sm:border-t-0" : ""
                    } ${idx >= 2 ? "sm:border-t sm:border-cloud-gray lg:border-t-0" : ""} lg:px-6 lg:first:pl-0 lg:last:pr-0`}
                  >
                    <div className="text-[13px] text-pewter">{kpi.label}</div>
                    <div className="tabular-data mt-2 font-display text-[30px] font-medium leading-none text-carbon">
                      {kpi.value}
                    </div>
                    <div
                      className={`mt-2 font-mono text-[12px] ${
                        kpi.accent ? "text-electric" : "text-pewter"
                      }`}
                    >
                      {kpi.delta}
                    </div>
                  </div>
                ))}
              </div>
            </>
          )
        )}
      </section>

      {/* Section 2: Full-bleed Light Ash Band — Controlled Ablation Chart & Breakdown */}
      {!loading && benchmark && benchmark.stages.length > 0 && (
        <section className="bg-light-ash py-14 sm:py-16">
          <div className="mx-auto grid max-w-[1383px] grid-cols-1 gap-8 px-5 sm:px-8 lg:grid-cols-12">
            {/* Bar Chart */}
            <div className="min-w-0 lg:col-span-7">
              <div className="mb-4 flex items-baseline justify-between gap-4">
                <h2 className="text-[17px] font-medium text-carbon">4-stage progression (%)</h2>
                <span className="font-mono text-[12px] text-pewter">
                  {benchmark.corpus_version}
                </span>
              </div>
              <div className="h-[320px] w-full rounded-btn bg-white p-4">
                <ResponsiveContainer width="100%" height="100%">
                  <BarChart data={chartData} margin={{ top: 12, right: 12, left: -12, bottom: 4 }}>
                    <CartesianGrid
                      strokeDasharray="2 4"
                      stroke="var(--color-cloud-gray)"
                      vertical={false}
                    />
                    <XAxis
                      dataKey="name"
                      tick={{ fill: "var(--color-graphite)", fontSize: 12 }}
                      axisLine={{ stroke: "var(--color-pale-silver)" }}
                      tickLine={false}
                    />
                    <YAxis
                      domain={[0, 100]}
                      tick={{ fill: "var(--color-pewter)", fontSize: 12 }}
                      axisLine={false}
                      tickLine={false}
                    />
                    <Tooltip
                      contentStyle={{
                        backgroundColor: "var(--color-white)",
                        border: "1px solid var(--color-pale-silver)",
                        borderRadius: "4px",
                        fontSize: "12.5px",
                      }}
                    />
                    <Legend wrapperStyle={{ fontSize: "12px", paddingTop: "8px" }} />
                    <Bar dataKey="Paper R@5" fill="var(--color-pale-silver)" radius={[2, 2, 0, 0]} />
                    <Bar
                      dataKey="Cross-Paper R@5"
                      fill="var(--color-silver-fog)"
                      radius={[2, 2, 0, 0]}
                    />
                    <Bar dataKey="Fact Coverage" fill="var(--color-carbon)" radius={[2, 2, 0, 0]} />
                    <Bar dataKey="Abstention" fill="var(--color-electric)" radius={[2, 2, 0, 0]} />
                  </BarChart>
                </ResponsiveContainer>
              </div>
              {benchmark.notes && (
                <p className="mt-3 max-w-[68ch] text-[13px] leading-relaxed text-pewter">
                  {benchmark.notes}
                </p>
              )}
            </div>

            {/* Stage Table + Active Runtime Stack */}
            <div className="flex min-w-0 flex-col justify-between gap-6 lg:col-span-5">
              <div>
                <div className="mb-4 flex flex-wrap items-center justify-between gap-3">
                  <h2 className="text-[17px] font-medium text-carbon">Stage breakdown</h2>
                  <div className="flex items-center gap-1 rounded-btn bg-white p-1 text-[12.5px]">
                    <button
                      type="button"
                      aria-pressed={tableView === "retrieval"}
                      onClick={() => setTableView("retrieval")}
                      className={`touch-target rounded-btn px-3 py-1.5 font-medium transition-colors duration-330 ease-tesla sm:min-h-[32px] sm:py-1 ${
                        tableView === "retrieval"
                          ? "bg-carbon text-white"
                          : "text-pewter hover:text-carbon"
                      }`}
                    >
                      Retrieval
                    </button>
                    <button
                      type="button"
                      aria-pressed={tableView === "quality"}
                      onClick={() => setTableView("quality")}
                      className={`touch-target rounded-btn px-3 py-1.5 font-medium transition-colors duration-330 ease-tesla sm:min-h-[32px] sm:py-1 ${
                        tableView === "quality"
                          ? "bg-carbon text-white"
                          : "text-pewter hover:text-carbon"
                      }`}
                    >
                      Judge & latency
                    </button>
                  </div>
                </div>

                <div className="overflow-x-auto rounded-btn bg-white">
                  {tableView === "retrieval" ? (
                    <table className="w-full text-left text-[13px]">
                      <thead>
                        <tr className="border-b border-pale-silver text-pewter">
                          <th className="px-4 py-3 font-medium">Stage</th>
                          <th className="px-3 py-3 font-medium">R@5</th>
                          <th className="px-3 py-3 font-medium">Fact</th>
                          <th className="px-3 py-3 font-medium">Cite</th>
                          <th className="px-3 py-3 font-medium">Abstain</th>
                        </tr>
                      </thead>
                      <tbody className="divide-y divide-cloud-gray">
                        {benchmark.stages.map((st, idx) => {
                          const isFinal = idx === benchmark.stages.length - 1;
                          return (
                            <tr
                              key={st.stage_id}
                              className={
                                isFinal
                                  ? "bg-light-ash/60 font-medium text-carbon"
                                  : "text-graphite"
                              }
                            >
                              <td className="px-4 py-3">Stage {idx + 1}</td>
                              <td className="tabular-data px-3 py-3 font-mono text-[12.5px]">
                                {fmtPct(st.recall_at_5)}
                              </td>
                              <td className="tabular-data px-3 py-3 font-mono text-[12.5px]">
                                {fmtPct(st.fact_coverage)}
                              </td>
                              <td className="tabular-data px-3 py-3 font-mono text-[12.5px]">
                                {fmtPct(st.citation_precision)}
                              </td>
                              <td
                                className={`tabular-data px-3 py-3 font-mono text-[12.5px] ${
                                  isFinal ? "text-electric" : ""
                                }`}
                              >
                                {fmtPct(st.abstention_accuracy)}
                              </td>
                            </tr>
                          );
                        })}
                      </tbody>
                    </table>
                  ) : (
                    <table className="w-full text-left text-[13px]">
                      <thead>
                        <tr className="border-b border-pale-silver text-pewter">
                          <th className="px-4 py-3 font-medium">Stage</th>
                          <th className="px-3 py-3 font-medium">Faith.</th>
                          <th className="px-3 py-3 font-medium">Correct.</th>
                          <th className="px-3 py-3 font-medium">p50</th>
                          <th className="px-3 py-3 font-medium">p95</th>
                        </tr>
                      </thead>
                      <tbody className="divide-y divide-cloud-gray">
                        {benchmark.stages.map((st, idx) => {
                          const isFinal = idx === benchmark.stages.length - 1;
                          return (
                            <tr
                              key={st.stage_id}
                              className={
                                isFinal
                                  ? "bg-light-ash/60 font-medium text-carbon"
                                  : "text-graphite"
                              }
                            >
                              <td className="px-4 py-3">Stage {idx + 1}</td>
                              <td className="tabular-data px-3 py-3 font-mono text-[12.5px]">
                                {fmtPct(st.faithfulness)}
                              </td>
                              <td className="tabular-data px-3 py-3 font-mono text-[12.5px]">
                                {fmtPct(st.answer_correctness)}
                              </td>
                              <td className="tabular-data px-3 py-3 font-mono text-[12.5px]">
                                {fmtLatency(st.p50_latency_ms)}
                              </td>
                              <td className="tabular-data px-3 py-3 font-mono text-[12.5px] text-pewter">
                                {fmtLatency(st.p95_latency_ms)}
                              </td>
                            </tr>
                          );
                        })}
                      </tbody>
                    </table>
                  )}
                </div>
              </div>

              {health && (
                <div className="rounded-btn bg-white p-5">
                  <div className="text-[14px] font-medium text-carbon">
                    Active runtime stack ($0 free-tier)
                  </div>
                  <dl className="mt-3 space-y-2 text-[12.5px]">
                    <div className="flex flex-wrap items-baseline justify-between gap-2 border-b border-cloud-gray pb-2">
                      <dt className="text-pewter">Synthesis</dt>
                      <dd className="break-all font-mono text-carbon">{health.models.synthesis}</dd>
                    </div>
                    <div className="flex flex-wrap items-baseline justify-between gap-2 border-b border-cloud-gray pb-2">
                      <dt className="text-pewter">Router & Grader</dt>
                      <dd className="break-all font-mono text-carbon">{health.models.router}</dd>
                    </div>
                    <div className="flex flex-wrap items-baseline justify-between gap-2 border-b border-cloud-gray pb-2">
                      <dt className="text-pewter">Embeddings</dt>
                      <dd className="break-all font-mono text-carbon">{health.models.embedding}</dd>
                    </div>
                    <div className="flex flex-wrap items-baseline justify-between gap-2 border-b border-cloud-gray pb-2">
                      <dt className="text-pewter">Reranker</dt>
                      <dd className="break-all font-mono text-carbon">{health.models.reranker}</dd>
                    </div>
                    <div className="flex flex-wrap items-baseline justify-between gap-2">
                      <dt className="text-pewter">Qdrant index</dt>
                      <dd className="tabular-data font-mono text-carbon">
                        {health.collections.arxiv_advanced ?? "—"} advanced /{" "}
                        {health.collections.arxiv_naive ?? "—"} naive
                      </dd>
                    </div>
                  </dl>
                </div>
              )}
            </div>
          </div>
        </section>
      )}

      {/* Section 3: Pure White 45-Paper Curated Corpus Explorer */}
      <section className="mx-auto max-w-[1383px] px-5 py-16 sm:px-8 sm:py-20">
        <div className="flex flex-col justify-between gap-5 sm:flex-row sm:items-end">
          <div>
            <h2 className="font-display text-[24px] font-medium text-carbon">
              Curated corpus{" "}
              {corpus ? `(${filteredPapers.length} of ${corpus.total_papers})` : ""}
            </h2>
            <p className="mt-1.5 text-[14px] text-pewter">
              Parsed offline with Docling preserving two-column reading order and 499 Markdown
              benchmark tables.
            </p>
          </div>

          <div className="relative w-full sm:w-80">
            <label htmlFor="corpus-search" className="sr-only">
              Search indexed arXiv papers by title, ID, or topic
            </label>
            <Search
              aria-hidden="true"
              className="pointer-events-none absolute left-3 top-1/2 h-4 w-4 -translate-y-1/2 text-pewter"
            />
            <input
              id="corpus-search"
              type="search"
              value={search}
              onChange={(e) => setSearch(e.target.value)}
              placeholder="Search title, arXiv ID, or topic..."
              disabled={!corpus}
              className="input-field min-h-[42px] w-full rounded-btn border border-pale-silver bg-white py-2 pl-9 pr-9 text-[16px] text-carbon transition-colors duration-330 ease-tesla focus:border-carbon focus:outline-none disabled:bg-light-ash disabled:opacity-60 sm:text-[14px]"
            />
            {search && (
              <button
                type="button"
                onClick={() => setSearch("")}
                aria-label="Clear search"
                className="absolute right-1.5 top-1/2 flex h-8 w-8 -translate-y-1/2 items-center justify-center rounded-btn text-pewter hover:bg-light-ash hover:text-carbon"
              >
                <X className="h-3.5 w-3.5" aria-hidden="true" />
              </button>
            )}
          </div>
        </div>

        {/* Category filter strip */}
        {corpus && (
          <div className="mt-6 flex flex-wrap items-center gap-2">
            {["all", "rag_retrieval", "llm_agents", "document_ai"].map((cat) => {
              const count =
                cat === "all" ? corpus.total_papers : corpus.categories?.[cat] || 0;
              const active = category === cat;
              return (
                <button
                  key={cat}
                  type="button"
                  aria-pressed={active}
                  onClick={() => setCategory(cat)}
                  className={`touch-target rounded-btn px-4 py-1.5 text-[13.5px] font-medium transition-colors duration-330 ease-tesla ${
                    active
                      ? "bg-carbon text-white"
                      : "bg-light-ash text-graphite hover:bg-cloud-gray"
                  }`}
                >
                  {CATEGORY_LABELS[cat]}{" "}
                  <span className={active ? "text-white/75" : "text-pewter"}>({count})</span>
                </button>
              );
            })}
          </div>
        )}

        {/* Distinct offline vs empty-search vs populated states */}
        {loading ? null : !corpus ? (
          <div className="mt-8 border-t border-cloud-gray py-12 text-[14px] text-pewter">
            The 45-paper catalog is unavailable while the backend is offline. Start FastAPI on port
            8000 and click <strong className="font-medium text-carbon">Retry</strong> above.
          </div>
        ) : filteredPapers.length === 0 ? (
          <div className="mt-8 flex flex-wrap items-center justify-between gap-4 border-t border-cloud-gray py-12 text-[14px] text-pewter">
            <span>
              No papers match &ldquo;{search}&rdquo; in {CATEGORY_LABELS[category]}.
            </span>
            <button
              type="button"
              onClick={() => {
                setSearch("");
                setCategory("all");
              }}
              className="btn-secondary px-4 text-[13.5px]"
            >
              Reset filters
            </button>
          </div>
        ) : (
          <div className="mt-8 grid grid-cols-1 gap-x-10 gap-y-2 md:grid-cols-2 lg:grid-cols-3">
            {filteredPapers.map((paper) => (
              <article
                key={paper.arxiv_id}
                className="corpus-item flex min-w-0 flex-col justify-between border-t border-cloud-gray py-6"
              >
                <div className="min-w-0">
                  <div className="flex flex-wrap items-baseline justify-between gap-2 text-[12px] text-pewter">
                    <span className="font-mono">arXiv:{paper.arxiv_id}</span>
                    <div className="flex items-baseline gap-3">
                      <span>{CATEGORY_LABELS[paper.category] || paper.category}</span>
                      <span className="tabular-data font-mono">{paper.year}</span>
                    </div>
                  </div>
                  <h3 className="mt-2 break-words text-[17px] font-medium leading-snug text-carbon">
                    {paper.short_name}
                  </h3>
                  <p className="mt-1 break-words text-[13.5px] leading-snug text-graphite">
                    {paper.title}
                  </p>
                  <p className="mt-2.5 break-words text-[13px] leading-relaxed text-pewter">
                    {paper.focus}
                  </p>
                </div>

                <div className="mt-4 flex flex-wrap items-center gap-6 text-[13.5px]">
                  {onAskPaper && (
                    <button
                      type="button"
                      onClick={() =>
                        onAskPaper(
                          `Summarize the core architecture, key empirical results, and limitations of ${paper.short_name} (arXiv:${paper.arxiv_id}).`
                        )
                      }
                      className="text-link touch-target inline-flex items-center font-medium text-carbon"
                    >
                      Ask paper
                    </button>
                  )}
                  <a
                    href={paper.abs_url || `https://arxiv.org/abs/${paper.arxiv_id}`}
                    target="_blank"
                    rel="noreferrer"
                    className="text-link touch-target inline-flex items-center"
                  >
                    Abstract
                  </a>
                  <a
                    href={paper.pdf_url || `https://arxiv.org/pdf/${paper.arxiv_id}.pdf`}
                    target="_blank"
                    rel="noreferrer"
                    className="text-link touch-target inline-flex items-center"
                  >
                    PDF
                  </a>
                </div>
              </article>
            ))}
          </div>
        )}
      </section>

      <footer className="safe-footer border-t border-cloud-gray bg-white pt-8 text-center text-[12.5px] text-pewter">
        ArXivMind by Tang Nhat Minh. Design system adapted from{" "}
        <a
          href="https://github.com/VoltAgent/awesome-design-md"
          target="_blank"
          rel="noreferrer"
          className="text-link text-[12.5px]"
        >
          VoltAgent/awesome-design-md
        </a>
        .
      </footer>
    </main>
  );
}

export default BenchmarkPage;
