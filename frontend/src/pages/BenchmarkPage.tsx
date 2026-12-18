import { ExternalLink, Search } from "lucide-react";
import { useEffect, useMemo, useState } from "react";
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

const CATEGORY_LABELS: Record<string, string> = {
  all: "All Papers",
  rag_retrieval: "RAG & Retrieval",
  llm_agents: "LLM Agents",
  document_ai: "Document AI",
};

function fmtPct(val: number | null | undefined): string {
  if (val === null || val === undefined) return "—";
  return `${(val * 100).toFixed(1)}%`;
}

export function BenchmarkPage() {
  const [benchmark, setBenchmark] = useState<BenchmarkResponse | null>(null);
  const [corpus, setCorpus] = useState<CorpusResponse | null>(null);
  const [health, setHealth] = useState<HealthResponse | null>(null);
  const [loading, setLoading] = useState(true);
  const [category, setCategory] = useState<string>("all");
  const [search, setSearch] = useState("");

  useEffect(() => {
    let mounted = true;
    Promise.all([
      fetchBenchmark().catch(() => null),
      fetchPapers().catch(() => null),
      fetchHealth().catch(() => null),
    ]).then(([b, c, h]) => {
      if (!mounted) return;
      setBenchmark(b);
      setCorpus(c);
      setHealth(h);
      setLoading(false);
    });
    return () => {
      mounted = false;
    };
  }, []);

  const chartData = useMemo(() => {
    if (!benchmark?.stages?.length) return [];
    const shortLabels = ["Stage 1: Naive", "Stage 2: Docling", "Stage 3: Hybrid", "Stage 4: ArXivMind"];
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
    const needle = search.trim().toLowerCase();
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
  }, [corpus, category, search]);

  const stage1 = benchmark?.stages?.[0];
  const stage4 = benchmark?.stages?.[benchmark.stages.length - 1];

  return (
    <main className="mx-auto max-w-[1383px] px-4 py-10 sm:px-8">
      {/* Header */}
      <div className="max-w-3xl">
        <h1 className="font-display text-[32px] font-medium leading-[1.2] text-carbon sm:text-[40px]">
          Ablation Study & Curated Corpus
        </h1>
        <p className="mt-2.5 text-[15px] text-pewter">
          Isolated 4-stage evaluation logged to Langfuse Cloud, paired with the full 45-paper arXiv
          research index powering ArXivMind.
        </p>
      </div>

      {loading ? (
        <div className="mt-10 rounded-card bg-light-ash p-10 text-center text-[14px] text-pewter">
          Loading benchmark metrics and corpus catalog...
        </div>
      ) : (
        <>
          {/* Top KPI strip — Monochrome + Electric Blue accent */}
          {stage4 && (
            <section className="mt-8 grid grid-cols-2 gap-3 sm:grid-cols-3 lg:grid-cols-5">
              {[
                {
                  label: "Paper Recall@5",
                  value: fmtPct(stage4.paper_recall_at_5 ?? stage4.recall_at_5),
                  delta: stage1
                    ? `+${(((stage4.recall_at_5 || 0) - (stage1.recall_at_5 || 0)) * 100).toFixed(1)}% vs Naive`
                    : "",
                },
                {
                  label: "Cross-Paper R@5",
                  value: fmtPct(stage4.cross_paper_recall_at_5),
                  delta: stage1
                    ? `+${(((stage4.cross_paper_recall_at_5 || 0) - (stage1.cross_paper_recall_at_5 || 0)) * 100).toFixed(1)}% vs Naive`
                    : "",
                },
                {
                  label: "Verbatim Fact Cov.",
                  value: fmtPct(stage4.fact_coverage),
                  delta: stage1
                    ? `+${(((stage4.fact_coverage || 0) - (stage1.fact_coverage || 0)) * 100).toFixed(1)}% vs Naive`
                    : "",
                },
                {
                  label: "Citation Precision",
                  value: fmtPct(stage4.citation_precision),
                  delta: "0 hallucinated IDs",
                },
                {
                  label: "Trap Abstention",
                  value: fmtPct(stage4.abstention_accuracy),
                  delta: stage1
                    ? `+${(((stage4.abstention_accuracy || 0) - (stage1.abstention_accuracy || 0)) * 100).toFixed(1)}% vs Naive`
                    : "",
                },
              ].map((kpi) => (
                <div key={kpi.label} className="rounded-card bg-light-ash p-5">
                  <div className="text-[12.5px] text-pewter">{kpi.label}</div>
                  <div className="mt-1.5 font-display text-[28px] font-medium text-carbon">
                    {kpi.value}
                  </div>
                  <div className="mt-1 font-mono text-[11.5px] text-electric">{kpi.delta}</div>
                </div>
              ))}
            </section>
          )}

          {/* Recharts 4-Stage Ablation Chart + Table */}
          {benchmark && benchmark.stages.length > 0 && (
            <section className="mt-8 grid grid-cols-1 gap-6 lg:grid-cols-12">
              <div className="rounded-card bg-light-ash p-6 lg:col-span-7">
                <div className="mb-4 flex items-center justify-between">
                  <h2 className="text-[17px] font-medium text-carbon">
                    4-Stage Controlled Ablation (%)
                  </h2>
                  <span className="font-mono text-[12px] text-pewter">
                    {benchmark.corpus_version}
                  </span>
                </div>
                <div className="h-[300px] w-full rounded-btn bg-white p-3">
                  <ResponsiveContainer width="100%" height="100%">
                    <BarChart data={chartData} margin={{ top: 10, right: 12, left: -12, bottom: 4 }}>
                      <CartesianGrid strokeDasharray="3 3" stroke="#EEEEEE" vertical={false} />
                      <XAxis dataKey="name" tick={{ fill: "#393C41", fontSize: 12 }} axisLine={{ stroke: "#D0D1D2" }} />
                      <YAxis domain={[0, 100]} tick={{ fill: "#5C5E62", fontSize: 12 }} axisLine={false} />
                      <Tooltip
                        contentStyle={{
                          backgroundColor: "#FFFFFF",
                          border: "1px solid #D0D1D2",
                          borderRadius: "4px",
                          fontSize: "12px",
                        }}
                      />
                      <Legend wrapperStyle={{ fontSize: "12px" }} />
                      <Bar dataKey="Paper R@5" fill="#D0D1D2" radius={[3, 3, 0, 0]} />
                      <Bar dataKey="Cross-Paper R@5" fill="#8E8E8E" radius={[3, 3, 0, 0]} />
                      <Bar dataKey="Fact Coverage" fill="#171A20" radius={[3, 3, 0, 0]} />
                      <Bar dataKey="Abstention" fill="#3E6AE1" radius={[3, 3, 0, 0]} />
                    </BarChart>
                  </ResponsiveContainer>
                </div>
                {benchmark.notes && (
                  <p className="mt-3 text-[12.5px] text-pewter">{benchmark.notes}</p>
                )}
              </div>

              {/* Active runtime stack & stage table */}
              <div className="flex flex-col justify-between gap-4 rounded-card bg-light-ash p-6 lg:col-span-5">
                <div>
                  <h2 className="text-[17px] font-medium text-carbon">Stage-by-Stage Breakdown</h2>
                  <div className="mt-4 overflow-x-auto rounded-btn bg-white">
                    <table className="w-full text-left text-[12.5px]">
                      <thead>
                        <tr className="border-b border-pale-silver text-carbon">
                          <th className="px-3 py-2.5 font-medium">Stage</th>
                          <th className="px-2 py-2.5 font-medium">R@5</th>
                          <th className="px-2 py-2.5 font-medium">Fact</th>
                          <th className="px-2 py-2.5 font-medium">Cite</th>
                          <th className="px-2 py-2.5 font-medium">Abs</th>
                        </tr>
                      </thead>
                      <tbody>
                        {benchmark.stages.map((st, idx) => (
                          <tr
                            key={st.stage_id}
                            className={`border-b border-cloud-gray last:border-0 ${
                              idx === benchmark.stages.length - 1 ? "font-medium text-carbon" : "text-graphite"
                            }`}
                          >
                            <td className="px-3 py-2.5">S{idx + 1}</td>
                            <td className="px-2 py-2.5 font-mono">{fmtPct(st.recall_at_5)}</td>
                            <td className="px-2 py-2.5 font-mono">{fmtPct(st.fact_coverage)}</td>
                            <td className="px-2 py-2.5 font-mono">{fmtPct(st.citation_precision)}</td>
                            <td className="px-2 py-2.5 font-mono text-electric">
                              {fmtPct(st.abstention_accuracy)}
                            </td>
                          </tr>
                        ))}
                      </tbody>
                    </table>
                  </div>
                </div>

                {health && (
                  <div className="rounded-btn bg-white p-4">
                    <div className="text-[12.5px] font-medium text-carbon">Live Production Stack ($0 Free-Tier)</div>
                    <div className="mt-2 grid grid-cols-1 gap-1 font-mono text-[11.5px] text-pewter">
                      <div>Synthesis: <span className="text-carbon">{health.models.synthesis}</span></div>
                      <div>Router / Grader: <span className="text-carbon">{health.models.router} / {health.models.grader}</span></div>
                      <div>Embed + Rerank: <span className="text-carbon">{health.models.embedding} + {health.models.reranker}</span></div>
                      <div>
                        Qdrant Chunks:{" "}
                        <span className="text-carbon">
                          {health.collections.arxiv_advanced ?? "—"} advanced / {health.collections.arxiv_naive ?? "—"} naive
                        </span>
                      </div>
                    </div>
                  </div>
                )}
              </div>
            </section>
          )}

          {/* 45-Paper Curated Corpus Explorer */}
          <section className="mt-12">
            <div className="flex flex-col justify-between gap-4 sm:flex-row sm:items-end">
              <div>
                <h2 className="font-display text-[22px] font-medium text-carbon">
                  Curated Corpus Explorer ({filteredPapers.length} / {corpus?.total_papers || 45})
                </h2>
                <p className="mt-1 text-[13.5px] text-pewter">
                  Parsed offline with Docling (2-column reading order + 499 intact Markdown tables).
                </p>
              </div>

              <div className="relative w-full sm:w-72">
                <Search className="pointer-events-none absolute left-3 top-1/2 h-4 w-4 -translate-y-1/2 text-silver-fog" />
                <input
                  type="text"
                  value={search}
                  onChange={(e) => setSearch(e.target.value)}
                  placeholder="Filter by paper, arXiv ID, or topic..."
                  className="w-full rounded-btn border border-pale-silver bg-white py-2 pl-9 pr-3 text-[13.5px] text-carbon placeholder:text-silver-fog focus:border-carbon focus:outline-none"
                />
              </div>
            </div>

            {/* Category filter pills */}
            <div className="mt-4 flex flex-wrap gap-2">
              {["all", "rag_retrieval", "llm_agents", "document_ai"].map((cat) => {
                const count =
                  cat === "all" ? corpus?.total_papers || 45 : corpus?.categories?.[cat] || 0;
                const active = category === cat;
                return (
                  <button
                    key={cat}
                    type="button"
                    onClick={() => setCategory(cat)}
                    className={`rounded-btn px-3.5 py-1.5 text-[13px] font-medium transition-colors duration-330 ease-tesla ${
                      active ? "bg-carbon text-white" : "bg-light-ash text-graphite hover:bg-cloud-gray"
                    }`}
                  >
                    {CATEGORY_LABELS[cat]} ({count})
                  </button>
                );
              })}
            </div>

            {/* 3-column minimalist paper grid (flat Light Ash cards, zero shadows) */}
            <div className="mt-6 grid grid-cols-1 gap-4 md:grid-cols-2 lg:grid-cols-3">
              {filteredPapers.map((paper) => (
                <article
                  key={paper.arxiv_id}
                  className="flex flex-col justify-between rounded-card bg-light-ash p-5"
                >
                  <div>
                    <div className="flex items-center justify-between font-mono text-[11.5px] text-pewter">
                      <span>arXiv:{paper.arxiv_id}</span>
                      <span>
                        {paper.year} · {CATEGORY_LABELS[paper.category] || paper.category}
                      </span>
                    </div>
                    <h3 className="mt-2 text-[16px] font-medium text-carbon">{paper.short_name}</h3>
                    <p className="mt-1 text-[13px] text-graphite">{paper.title}</p>
                    <p className="mt-2 text-[12.5px] text-pewter">{paper.focus}</p>
                  </div>
                  <div className="mt-4 flex items-center gap-4 border-t border-cloud-gray pt-3 text-[13px]">
                    <a
                      href={paper.abs_url || `https://arxiv.org/abs/${paper.arxiv_id}`}
                      target="_blank"
                      rel="noreferrer"
                      className="flex items-center gap-1 text-pewter transition-colors duration-330 ease-tesla hover:text-carbon"
                    >
                      Abstract
                      <ExternalLink className="h-3 w-3" />
                    </a>
                    <a
                      href={paper.pdf_url || `https://arxiv.org/pdf/${paper.arxiv_id}.pdf`}
                      target="_blank"
                      rel="noreferrer"
                      className="flex items-center gap-1 font-medium text-electric transition-colors duration-330 ease-tesla hover:underline"
                    >
                      PDF
                      <ExternalLink className="h-3 w-3" />
                    </a>
                  </div>
                </article>
              ))}
            </div>
          </section>
        </>
      )}

      <footer className="mt-16 border-t border-cloud-gray pt-6 text-center text-[12px] text-silver-fog">
        ArXivMind · Built by Tang Nhat Minh · UI design tokens adapted from{" "}
        <a
          href="https://github.com/VoltAgent/awesome-design-md"
          target="_blank"
          rel="noreferrer"
          className="text-pewter underline-offset-2 hover:underline"
        >
          VoltAgent/awesome-design-md
        </a>{" "}
        (MIT).
      </footer>
    </main>
  );
}
