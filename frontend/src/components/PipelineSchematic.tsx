/**
 * Precision architectural diagram of the ArXivMind LangGraph Corrective RAG pipeline:
 * - Desktop & tablet (sm+): horizontal hairline SVG schematic
 * - Mobile (<sm): native vertical sequence list at full readable 14px scale
 */
export function PipelineSchematic() {
  const nodes = [
    { x: 18, label: "Semantic Cache", sub: "L1 RAM / L2 Qdrant" },
    { x: 188, label: "45-Paper Router", sub: "Filter & decompose" },
    { x: 358, label: "Hybrid + Rerank", sub: "BM25 RRF & Jina v2" },
    { x: 528, label: "Evidence Grader", sub: "Sufficiency check", accent: true },
    { x: 698, label: "Cited Synthesis", sub: "Inline arXiv links" },
  ];

  return (
    <figure className="mx-auto w-full max-w-[880px]">
      {/* Native vertical pipeline sequence on phones (<640px) — zero side-scroll */}
      <ol
        aria-label="ArXivMind LangGraph Corrective RAG pipeline stages"
        className="space-y-3 text-left sm:hidden"
      >
        {nodes.map((node, idx) => (
          <li
            key={node.label}
            className={`rounded-btn border px-4 py-3 ${
              node.accent
                ? "border-electric bg-electric/15"
                : "border-white/20 bg-white/[0.03]"
            }`}
          >
            <div className="flex items-baseline justify-between gap-3">
              <span className="text-[14px] font-medium text-white">
                {idx + 1}. {node.label}
              </span>
              <span className="font-mono text-[11.5px] text-white/70">{node.sub}</span>
            </div>
            {node.accent && (
              <div className="mt-2 flex flex-wrap gap-x-4 gap-y-1 border-t border-white/15 pt-2 text-[12px] text-white/75">
                <span>Self-corrective retry (max 1)</span>
                <span>Strict abstention</span>
              </div>
            )}
          </li>
        ))}
      </ol>

      {/* Horizontal precision SVG schematic on tablet & desktop (sm+) */}
      <div className="hidden sm:block">
        <svg
          viewBox="0 0 880 148"
          fill="none"
          xmlns="http://www.w3.org/2000/svg"
          className="h-auto w-full"
          role="img"
          aria-labelledby="pipeline-schematic-title pipeline-schematic-desc"
        >
          <title id="pipeline-schematic-title">
            ArXivMind LangGraph Corrective RAG pipeline
          </title>
          <desc id="pipeline-schematic-desc">
            Five-stage architecture: Semantic Cache, 45-Paper Router, Hybrid BM25 RRF and Jina v2
            Rerank, Evidence Grader with a maximum one-time self-corrective retry loop and strict
            abstention branch, and Cited Synthesis.
          </desc>

          {/* Main horizontal pipeline connectors */}
          {[162, 332, 502, 672].map((x) => (
            <g key={x} aria-hidden="true">
              <line
                x1={x}
                y1={42}
                x2={x + 24}
                y2={42}
                stroke="var(--color-on-dark-line)"
                strokeWidth="1"
              />
              <polyline
                points={`${x + 20},38 ${x + 25},42 ${x + 20},46`}
                stroke="var(--color-on-dark-arrow)"
                strokeWidth="1"
                fill="none"
              />
            </g>
          ))}

          {/* Self-corrective retry loop: Evidence Grader -> Hybrid + Rerank */}
          <path
            d="M 584 72 L 584 110 L 430 110 L 430 75"
            stroke="var(--color-electric)"
            strokeWidth="1.25"
            fill="none"
            aria-hidden="true"
          />
          <polyline
            points="426,79 430,73 434,79"
            stroke="var(--color-electric)"
            strokeWidth="1.25"
            fill="none"
            aria-hidden="true"
          />
          <text
            x="507"
            y="130"
            textAnchor="middle"
            fill="var(--color-on-dark-muted)"
            fontSize="11"
            fontFamily="DM Sans, -apple-system, sans-serif"
          >
            Self-corrective retry (max 1)
          </text>

          {/* Strict abstention guardrail branch */}
          <path
            d="M 616 72 L 616 110 L 770 110"
            stroke="var(--color-on-dark-line)"
            strokeWidth="1"
            strokeDasharray="3 3"
            fill="none"
            aria-hidden="true"
          />
          <polyline
            points="766,106 771,110 766,114"
            stroke="var(--color-on-dark-arrow)"
            strokeWidth="1"
            fill="none"
            aria-hidden="true"
          />
          <text
            x="770"
            y="130"
            textAnchor="middle"
            fill="var(--color-on-dark-muted)"
            fontSize="11"
            fontFamily="DM Sans, -apple-system, sans-serif"
          >
            Strict abstention
          </text>

          {/* Stage nodes */}
          {nodes.map((node) => (
            <g key={node.label}>
              <rect
                x={node.x}
                y={14}
                width={144}
                height={56}
                rx={4}
                fill={node.accent ? "var(--color-electric-tint)" : "var(--color-on-dark-surface)"}
                stroke={node.accent ? "var(--color-electric)" : "var(--color-on-dark-line)"}
                strokeWidth="1"
              />
              <text
                x={node.x + 72}
                y={38}
                textAnchor="middle"
                fill="var(--color-white)"
                fontSize="12.5"
                fontWeight="500"
                fontFamily="DM Sans, -apple-system, sans-serif"
              >
                {node.label}
              </text>
              <text
                x={node.x + 72}
                y={56}
                textAnchor="middle"
                fill="var(--color-on-dark-muted)"
                fontSize="11"
                fontFamily="IBM Plex Mono, monospace"
              >
                {node.sub}
              </text>
            </g>
          ))}
        </svg>
      </div>
    </figure>
  );
}
