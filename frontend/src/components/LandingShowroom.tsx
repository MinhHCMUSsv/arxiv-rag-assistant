import { ArrowUp } from "lucide-react";
import { type KeyboardEvent, useRef, useState } from "react";
import { RESEARCH_SAMPLE_PROMPTS } from "../lib/samplePrompts";
import type { PageTab } from "./Navbar";
import { PipelineSchematic } from "./PipelineSchematic";

interface LandingShowroomProps {
  input: string;
  onInputChange: (value: string) => void;
  useCache: boolean;
  onUseCacheChange: (value: boolean) => void;
  validationMsg: string | null;
  maxQueryLen: number;
  onSubmitQuery: (overrideQuery?: string) => void;
  onNavigateTab?: (tab: PageTab) => void;
}

type SpecimenId = "table" | "cross" | "abstain";

interface SpecimenTab {
  id: SpecimenId;
  label: string;
  routeLabel: string;
  verdictLabel: string;
  query: string;
  queryLang?: "en" | "vi";
  citations: string[];
  trace: string[];
}

const SPECIMEN_TABS: SpecimenTab[] = [
  {
    id: "table",
    label: "Table extraction",
    routeLabel: "Single paper",
    verdictLabel: "Grounded",
    query:
      "Theo bảng kết quả F1 của HippoRAG 2 (dùng Llama-3.3-70B-Instruct), HippoRAG 2 đạt bao nhiêu điểm trên MuSiQue, HotpotQA và điểm trung bình so với HippoRAG bản cũ?",
    queryLang: "vi",
    citations: ["arXiv:2502.14802, Table 1"],
    trace: ["Cache", "Router", "Hybrid RRF", "Jina v2", "Grader", "Cited"],
  },
  {
    id: "cross",
    label: "Cross-paper",
    routeLabel: "Cross-paper",
    verdictLabel: "Grounded",
    query:
      "Compare how GraphRAG and LightRAG construct and query graph indexes, and why LightRAG lowers token cost.",
    citations: ["arXiv:2404.16130, Sec. 3", "arXiv:2410.05779, Sec. 3"],
    trace: ["Cache", "Fan-out (2)", "Hybrid RRF", "Jina v2", "Grader", "Cited"],
  },
  {
    id: "abstain",
    label: "Abstention",
    routeLabel: "Corpus-wide",
    verdictLabel: "Abstained",
    query:
      "What is DeepSeek-R1's exact pass@1 score on AIME 2024 and how does its GRPO reward shaping work?",
    citations: [],
    trace: ["Cache", "Router", "Hybrid RRF", "Grader", "Retry (1)", "Abstain"],
  },
];

const FAILURE_MODES = [
  {
    title: "Intact two-column tables",
    problem:
      "Fixed-window text splitters shred multi-column PDFs and sever table headers from numeric rows.",
    solution:
      "Docling (DocLayNet + TableFormer) extracts 499 Markdown benchmark tables intact with parent-table sibling stitching.",
  },
  {
    title: "Balanced cross-paper retrieval",
    problem:
      "Single dense queries collapse onto whichever paper repeats the most generic keywords.",
    solution:
      "A 45-paper Router decomposes comparisons into parallel per-paper sub-queries, fuses Dense + BM25 RRF, and reranks with Jina v2.",
  },
  {
    title: "Anti-hallucination abstention",
    problem:
      "LLMs silently fill missing benchmark scores from pretraining memory when evidence is absent.",
    solution:
      "LangGraph Evidence Grading retries once with broadened filters, then refuses explicitly when the corpus lacks proof.",
  },
];

const CORPUS_TRACKS = [
  {
    name: "RAG and retrieval",
    count: "21 papers",
    description:
      "Adaptive, corrective, graph-based, and hierarchical retrieval alongside multilingual embeddings.",
    papers: [
      { name: "Self-RAG", id: "2310.11511" },
      { name: "Corrective RAG", id: "2401.15884" },
      { name: "RAPTOR", id: "2401.18059" },
      { name: "GraphRAG", id: "2404.16130" },
      { name: "HippoRAG 2", id: "2502.14802" },
      { name: "LightRAG", id: "2410.05779" },
      { name: "RAGAS", id: "2309.15217" },
      { name: "BGE M3", id: "2402.03216" },
    ],
  },
  {
    name: "LLM agents and reasoning",
    count: "13 papers",
    description:
      "Tool-use loops, multi-agent software workflows, search-guided reasoning, and OS benchmarks.",
    papers: [
      { name: "ReAct", id: "2210.03629" },
      { name: "Reflexion", id: "2303.11366" },
      { name: "Tree of Thoughts", id: "2305.10601" },
      { name: "Toolformer", id: "2302.04761" },
      { name: "MetaGPT", id: "2308.00352" },
      { name: "AutoGen", id: "2308.08155" },
      { name: "OSWorld", id: "2404.07972" },
      { name: "SWE-agent", id: "2405.15793" },
    ],
  },
  {
    name: "Document AI and long-context",
    count: "11 papers",
    description:
      "Layout-aware PDF conversion, visual document retrieval, and effective context-length benchmarks.",
    papers: [
      { name: "Lost in the Middle", id: "2307.03172" },
      { name: "Nougat", id: "2308.13418" },
      { name: "ColPali", id: "2407.01449" },
      { name: "Docling", id: "2408.09869" },
      { name: "MinerU", id: "2409.18839" },
      { name: "OmniDocBench", id: "2412.07626" },
      { name: "LongBench v2", id: "2412.15204" },
      { name: "SmolDocling", id: "2503.11576" },
    ],
  },
];

export function LandingShowroom({
  input,
  onInputChange,
  useCache,
  onUseCacheChange,
  validationMsg,
  maxQueryLen,
  onSubmitQuery,
  onNavigateTab,
}: LandingShowroomProps) {
  const [activeSpecimen, setActiveSpecimen] = useState<SpecimenId>("table");
  const tabRefs = useRef<Record<SpecimenId, HTMLButtonElement | null>>({
    table: null,
    cross: null,
    abstain: null,
  });

  const specimen = SPECIMEN_TABS.find((t) => t.id === activeSpecimen) || SPECIMEN_TABS[0];

  const handleSpecimenKeyDown = (e: KeyboardEvent<HTMLButtonElement>, currentIdx: number) => {
    if (e.key === "ArrowRight" || e.key === "ArrowLeft" || e.key === "Home" || e.key === "End") {
      e.preventDefault();
      const nextIdx =
        e.key === "Home"
          ? 0
          : e.key === "End"
            ? SPECIMEN_TABS.length - 1
            : e.key === "ArrowRight"
              ? (currentIdx + 1) % SPECIMEN_TABS.length
              : (currentIdx - 1 + SPECIMEN_TABS.length) % SPECIMEN_TABS.length;
      const nextId = SPECIMEN_TABS[nextIdx].id;
      setActiveSpecimen(nextId);
      tabRefs.current[nextId]?.focus();
    }
  };

  return (
    <main id="main-content" className="bg-white">
      {/* ===================================================================
       * HERO: Pure White Asymmetric Split (Editorial Command + Live Specimen)
       * =================================================================== */}
      <section className="mx-auto max-w-[1383px] px-5 pb-16 pt-10 sm:px-8 lg:pb-24 lg:pt-16">
        <div className="grid grid-cols-1 items-start gap-12 lg:grid-cols-12 lg:gap-12 xl:gap-16">
          {/* Left 6 columns: Monumental typography + command bar + quick prompts */}
          <div className="min-w-0 lg:col-span-6">
            <h1 className="font-display text-[clamp(2rem,4.4vw,3rem)] font-medium leading-[1.08] tracking-[-0.02em] text-carbon">
              Scientific answers grounded in 45 arXiv papers.
            </h1>

            <p className="mt-5 max-w-[52ch] text-[15.5px] font-normal leading-[1.6] text-pewter">
              Interrogate two-column PDFs, 499 intact Docling benchmark tables, and cross-paper
              trade-offs with clickable arXiv citations and strict out-of-corpus abstention.
            </p>

            {/* Unified Command Bar */}
            <form
              onSubmit={(e) => {
                e.preventDefault();
                onSubmitQuery();
              }}
              noValidate
              className="mt-8 flex flex-col gap-2 rounded-btn border border-pale-silver bg-white p-1.5 transition-colors duration-330 ease-tesla focus-within:border-carbon sm:flex-row sm:items-center"
            >
              <label htmlFor="showroom-query" className="sr-only">
                Ask a research question across 45 arXiv papers
              </label>
              <input
                id="showroom-query"
                type="text"
                value={input}
                onChange={(e) => onInputChange(e.target.value)}
                placeholder="Ask a question in English or Vietnamese..."
                aria-invalid={Boolean(validationMsg)}
                aria-describedby={validationMsg ? "showroom-query-error" : undefined}
                className="input-field min-h-[44px] flex-1 bg-transparent px-3 py-2 text-[16px] text-carbon focus:outline-none sm:text-[14.5px]"
                maxLength={maxQueryLen}
              />
              <button
                type="submit"
                className="btn-primary flex min-h-[42px] items-center justify-center gap-2 px-6 sm:w-[136px]"
              >
                Ask
                <ArrowUp className="h-4 w-4" aria-hidden="true" />
              </button>
            </form>

            {(validationMsg || input.length > 1000) && (
              <div className="mt-2 flex items-center justify-between gap-2 text-[12.5px]">
                {validationMsg ? (
                  <p id="showroom-query-error" role="alert" className="text-carbon">
                    {validationMsg}
                  </p>
                ) : (
                  <span />
                )}
                {input.length > 1000 && (
                  <span className="tabular-data font-mono text-pewter">
                    {input.length}/{maxQueryLen}
                  </span>
                )}
              </div>
            )}

            {/* Quiet controls & secondary route links */}
            <div className="mt-3.5 flex flex-wrap items-center justify-between gap-x-6 gap-y-2 text-[13px] text-pewter">
              <label className="touch-target flex cursor-pointer items-center gap-2 py-1">
                <input
                  type="checkbox"
                  checked={useCache}
                  onChange={(e) => onUseCacheChange(e.target.checked)}
                  className="h-4 w-4 accent-electric"
                />
                Use 2-Tier Semantic Cache
              </label>

              {onNavigateTab && (
                <div className="flex flex-wrap items-center gap-5">
                  <button
                    type="button"
                    onClick={() => onNavigateTab("compare")}
                    className="text-link touch-target inline-flex items-center text-[13px]"
                  >
                    Compare Naive vs CRAG
                  </button>
                  <button
                    type="button"
                    onClick={() => onNavigateTab("benchmark")}
                    className="text-link touch-target inline-flex items-center text-[13px]"
                  >
                    Ablation study
                  </button>
                </div>
              )}
            </div>

            {/* Clean editorial prompt list — zero gray boxes */}
            <div className="mt-9 border-t border-cloud-gray pt-5">
              <div className="mb-2 text-[13px] font-medium text-carbon">
                Try a verified benchmark query
              </div>
              <div className="divide-y divide-cloud-gray">
                {RESEARCH_SAMPLE_PROMPTS.map((sp) => (
                  <button
                    key={sp.id}
                    type="button"
                    onClick={() => onSubmitQuery(sp.query)}
                    className="group flex min-h-[44px] w-full items-baseline justify-between gap-4 py-3 text-left transition-colors duration-330 ease-tesla hover:bg-light-ash/70 sm:px-2"
                  >
                    <span
                      lang={sp.lang}
                      className="min-w-0 break-words text-[14.5px] font-medium text-carbon transition-colors duration-330 ease-tesla group-hover:text-electric"
                    >
                      {sp.title}
                    </span>
                    <span className="shrink-0 text-[12.5px] text-pewter">{sp.category}</span>
                  </button>
                ))}
              </div>
            </div>
          </div>

          {/* Right 6 columns: Interactive Proof Specimen (the memorable centerpiece) */}
          <div className="min-w-0 lg:col-span-6">
            <div className="rounded-card bg-light-ash p-4 sm:p-6">
              {/* Specimen switcher header */}
              <div className="flex flex-wrap items-center justify-between gap-3 pb-4">
                <div
                  className="flex max-w-full items-center gap-1 overflow-x-auto"
                  role="tablist"
                  aria-label="Verified output specimens"
                >
                  {SPECIMEN_TABS.map((tab, idx) => {
                    const selected = tab.id === activeSpecimen;
                    return (
                      <button
                        key={tab.id}
                        ref={(el) => {
                          tabRefs.current[tab.id] = el;
                        }}
                        id={`specimen-tab-${tab.id}`}
                        type="button"
                        role="tab"
                        aria-selected={selected}
                        aria-controls={`specimen-panel-${tab.id}`}
                        tabIndex={selected ? 0 : -1}
                        onClick={() => setActiveSpecimen(tab.id)}
                        onKeyDown={(e) => handleSpecimenKeyDown(e, idx)}
                        className={`touch-target shrink-0 rounded-btn px-3 py-1.5 text-[13px] font-medium transition-colors duration-330 ease-tesla ${
                          selected
                            ? "bg-white text-carbon"
                            : "text-pewter hover:text-carbon"
                        }`}
                      >
                        {tab.label}
                      </button>
                    );
                  })}
                </div>

                <span className="text-[12px] text-pewter">Verified corpus output</span>
              </div>

              {/* Pure White specimen card */}
              <div
                id={`specimen-panel-${specimen.id}`}
                role="tabpanel"
                aria-labelledby={`specimen-tab-${specimen.id}`}
                className="rounded-btn border border-cloud-gray bg-white p-5 sm:p-6"
              >
                {/* Specimen query bar */}
                <div className="flex items-start justify-between gap-4 border-b border-cloud-gray pb-4">
                  <p
                    lang={specimen.queryLang}
                    className="min-w-0 break-words text-[13.5px] leading-relaxed text-carbon"
                  >
                    {specimen.query}
                  </p>
                  <span
                    className={`shrink-0 rounded-btn px-2 py-0.5 text-[12px] font-medium ${
                      specimen.id === "abstain"
                        ? "bg-carbon text-white"
                        : "bg-light-ash text-carbon"
                    }`}
                  >
                    {specimen.verdictLabel}
                  </span>
                </div>

                {/* Specimen authentic data output */}
                <div className="mt-5">
                  {specimen.id === "table" && (
                    <div>
                      <p lang="vi" className="text-[13.5px] leading-relaxed text-graphite">
                        Trên bộ đánh giá F1 với{" "}
                        <strong className="font-medium text-carbon">Llama-3.3-70B-Instruct</strong>,
                        HippoRAG 2 vượt trội so với HippoRAG bản cũ ở cả hai tập multi-hop và điểm
                        trung bình:
                      </p>
                      <div className="mt-4 overflow-x-auto">
                        <table className="w-full border-collapse text-left text-[13px]">
                          <thead>
                            <tr className="border-b border-pale-silver bg-light-ash text-carbon">
                              <th className="px-3 py-2 font-medium">Method</th>
                              <th className="px-3 py-2 font-medium">MuSiQue</th>
                              <th className="px-3 py-2 font-medium">HotpotQA</th>
                              <th className="px-3 py-2 font-medium">Average</th>
                            </tr>
                          </thead>
                          <tbody className="divide-y divide-cloud-gray">
                            <tr className="text-pewter">
                              <td className="px-3 py-2.5">HippoRAG (reproduced)</td>
                              <td className="tabular-data px-3 py-2.5 font-mono">35.1</td>
                              <td className="tabular-data px-3 py-2.5 font-mono">63.5</td>
                              <td className="tabular-data px-3 py-2.5 font-mono">53.1</td>
                            </tr>
                            <tr className="font-medium text-carbon">
                              <td className="px-3 py-2.5">HippoRAG 2</td>
                              <td className="tabular-data px-3 py-2.5 font-mono">48.6</td>
                              <td className="tabular-data px-3 py-2.5 font-mono">75.5</td>
                              <td className="tabular-data px-3 py-2.5 font-mono text-electric">
                                59.8
                              </td>
                            </tr>
                          </tbody>
                        </table>
                      </div>
                    </div>
                  )}

                  {specimen.id === "cross" && (
                    <div>
                      <p className="text-[13.5px] leading-relaxed text-graphite">
                        Both systems build entity-relation knowledge graphs, but differ sharply in
                        query-time LLM cost and incremental updates:
                      </p>
                      <div className="mt-4 overflow-x-auto">
                        <table className="w-full border-collapse text-left text-[13px]">
                          <thead>
                            <tr className="border-b border-pale-silver bg-light-ash text-carbon">
                              <th className="px-3 py-2 font-medium">Axis</th>
                              <th className="px-3 py-2 font-medium">GraphRAG</th>
                              <th className="px-3 py-2 font-medium">LightRAG</th>
                            </tr>
                          </thead>
                          <tbody className="divide-y divide-cloud-gray text-graphite">
                            <tr>
                              <td className="px-3 py-2.5 font-medium text-carbon">Indexing</td>
                              <td className="px-3 py-2.5">Hierarchical Leiden communities</td>
                              <td className="px-3 py-2.5">Entity/relation key-value profiles</td>
                            </tr>
                            <tr>
                              <td className="px-3 py-2.5 font-medium text-carbon">Querying</td>
                              <td className="px-3 py-2.5">Map-reduce across all communities</td>
                              <td className="px-3 py-2.5">Dual-level (low + high) retrieval</td>
                            </tr>
                            <tr>
                              <td className="px-3 py-2.5 font-medium text-carbon">Cost</td>
                              <td className="px-3 py-2.5">High token usage per global query</td>
                              <td className="px-3 py-2.5">Incremental updates, far fewer calls</td>
                            </tr>
                          </tbody>
                        </table>
                      </div>
                    </div>
                  )}

                  {specimen.id === "abstain" && (
                    <div className="rounded-btn bg-light-ash p-4">
                      <div className="text-[14px] font-medium text-carbon">
                        Insufficient Evidence in Corpus (Abstention)
                      </div>
                      <p className="mt-2 text-[13.5px] leading-relaxed text-graphite">
                        I cannot provide a verified AIME 2024 pass@1 score or GRPO breakdown for
                        DeepSeek-R1 without risking hallucination.
                      </p>
                      <div className="mt-3 border-t border-pale-silver/70 pt-3 text-[12.5px] text-pewter">
                        Reason: DeepSeek-R1 is not included in the curated 45-paper corpus
                        (2022–2025).
                      </div>
                    </div>
                  )}
                </div>

                {/* Grounded citation + trace footer inside specimen */}
                <div className="mt-5 border-t border-cloud-gray pt-4">
                  <div className="flex flex-wrap items-center justify-between gap-3">
                    <div className="flex flex-wrap items-center gap-2">
                      {specimen.citations.length > 0 ? (
                        specimen.citations.map((cit) => (
                          <span
                            key={cit}
                            className="rounded-btn bg-light-ash px-2 py-1 font-mono text-[11.5px] text-carbon"
                          >
                            {cit}
                          </span>
                        ))
                      ) : (
                        <span className="text-[12px] text-pewter">
                          Zero fabricated citations
                        </span>
                      )}
                    </div>

                    <button
                      type="button"
                      onClick={() => onSubmitQuery(specimen.query)}
                      className="text-link touch-target inline-flex items-center text-[13px] font-medium text-carbon"
                    >
                      Run this live
                    </button>
                  </div>

                  {/* Quiet execution trace strip */}
                  <ol className="mt-3 flex flex-wrap items-center gap-1.5 text-[11.5px] text-pewter">
                    {specimen.trace.map((step, i) => (
                      <li key={`${step}-${i}`} className="flex items-center gap-1.5">
                        <span
                          className={
                            i === specimen.trace.length - 1 ? "font-medium text-carbon" : ""
                          }
                        >
                          {step}
                        </span>
                        {i < specimen.trace.length - 1 && (
                          <span aria-hidden="true" className="text-pale-silver">
                            /
                          </span>
                        )}
                      </li>
                    ))}
                  </ol>
                </div>
              </div>
            </div>
          </div>
        </div>
      </section>

      {/* ===================================================================
       * CONTRAST BAND: Full-bleed Carbon Dark (#171A20) Architecture Proof
       * =================================================================== */}
      <section className="bg-carbon py-16 text-white sm:py-24">
        <div className="mx-auto max-w-[1383px] px-5 sm:px-8">
          <div className="max-w-[660px]">
            <h2 className="font-display text-[26px] font-medium leading-[1.2] text-white sm:text-[34px]">
              Engineered for the failure modes that break Naive RAG.
            </h2>
            <p className="mt-3 text-[15px] leading-relaxed text-white/75">
              Every architectural layer maps to a measurable retrieval or grounding bottleneck across
              dense scientific PDFs.
            </p>
          </div>

          <div className="mt-12 grid grid-cols-1 gap-10 md:grid-cols-3">
            {FAILURE_MODES.map((item) => (
              <div key={item.title} className="border-t border-white/15 pt-5">
                <h3 className="text-[17px] font-medium text-white">{item.title}</h3>
                <p className="mt-2.5 text-[14px] leading-relaxed text-white/65">{item.problem}</p>
                <p className="mt-3 text-[14px] leading-relaxed text-white/90">{item.solution}</p>
              </div>
            ))}
          </div>

          <div className="mt-14 border-t border-white/12 pt-12">
            <PipelineSchematic />
          </div>
        </div>
      </section>

      {/* ===================================================================
       * CORPUS SHOWCASE: Three Curated Research Tracks (Pure White Gallery)
       * =================================================================== */}
      <section className="mx-auto max-w-[1383px] px-5 py-16 sm:px-8 sm:py-24">
        <div className="flex flex-col justify-between gap-4 sm:flex-row sm:items-end">
          <div className="max-w-[640px]">
            <h2 className="font-display text-[26px] font-medium leading-[1.2] text-carbon sm:text-[32px]">
              Three interconnected research domains
            </h2>
            <p className="mt-2.5 text-[15px] leading-relaxed text-pewter">
              45 verified arXiv papers (2022–2025) selected for high terminology overlap — click any
              paper to interrogate its methodology, tables, and limitations immediately.
            </p>
          </div>

          {onNavigateTab && (
            <button
              type="button"
              onClick={() => onNavigateTab("benchmark")}
              className="btn-secondary self-start px-5 sm:self-auto"
            >
              Browse all 45 papers
            </button>
          )}
        </div>

        <div className="mt-12 grid grid-cols-1 gap-10 lg:grid-cols-3">
          {CORPUS_TRACKS.map((track) => (
            <div key={track.name} className="border-t border-cloud-gray pt-6">
              <div className="flex items-baseline justify-between gap-3">
                <h3 className="text-[18px] font-medium text-carbon">{track.name}</h3>
                <span className="tabular-data font-mono text-[12.5px] text-pewter">
                  {track.count}
                </span>
              </div>
              <p className="mt-2 text-[14px] leading-relaxed text-pewter">{track.description}</p>

              <div className="mt-5 flex flex-wrap gap-2.5 sm:gap-2">
                {track.papers.map((paper) => (
                  <button
                    key={paper.id}
                    type="button"
                    onClick={() =>
                      onSubmitQuery(
                        `Summarize the core architecture, key empirical results, and limitations of ${paper.name} (arXiv:${paper.id}).`
                      )
                    }
                    className="touch-target rounded-btn bg-light-ash px-3.5 py-2 text-[13px] font-medium text-carbon transition-colors duration-330 ease-tesla hover:bg-carbon hover:text-white sm:py-1.5"
                    title={`Ask ArXivMind about ${paper.name} (arXiv:${paper.id})`}
                  >
                    {paper.name}
                  </button>
                ))}
              </div>
            </div>
          ))}
        </div>
      </section>

      <footer className="safe-footer border-t border-cloud-gray bg-white pt-8 text-center text-[12.5px] text-pewter">
        ArXivMind by Tang Nhat Minh. 45 curated arXiv papers indexed in Qdrant on a $0 free-tier
        stack.
      </footer>
    </main>
  );
}
