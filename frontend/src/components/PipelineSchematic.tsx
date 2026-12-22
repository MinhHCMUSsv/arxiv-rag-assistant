/**
 * Precision hairline architectural diagram of the ArXivMind LangGraph Corrective RAG
 * pipeline rendered on the Carbon Dark (#171A20) showroom stage.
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
    <figure className="mx-auto w-full max-w-[880px] overflow-x-auto pb-2">
      <svg
        viewBox="0 0 880 148"
        fill="none"
        xmlns="http://www.w3.org/2000/svg"
        className="h-auto w-full min-w-[640px]"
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
              stroke="rgba(255,255,255,0.28)"
              strokeWidth="1"
            />
            <polyline
              points={`${x + 20},38 ${x + 25},42 ${x + 20},46`}
              stroke="rgba(255,255,255,0.38)"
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
          fill="rgba(255,255,255,0.72)"
          fontSize="11"
          fontFamily="DM Sans, -apple-system, sans-serif"
        >
          Self-corrective retry (max 1)
        </text>

        {/* Strict abstention guardrail branch */}
        <path
          d="M 616 72 L 616 110 L 770 110"
          stroke="rgba(255,255,255,0.28)"
          strokeWidth="1"
          strokeDasharray="3 3"
          fill="none"
          aria-hidden="true"
        />
        <polyline
          points="766,106 771,110 766,114"
          stroke="rgba(255,255,255,0.42)"
          strokeWidth="1"
          fill="none"
          aria-hidden="true"
        />
        <text
          x="770"
          y="130"
          textAnchor="middle"
          fill="rgba(255,255,255,0.68)"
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
              fill={node.accent ? "rgba(62, 106, 225, 0.14)" : "rgba(255,255,255,0.03)"}
              stroke={node.accent ? "var(--color-electric)" : "rgba(255,255,255,0.22)"}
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
              fill="rgba(255,255,255,0.65)"
              fontSize="11"
              fontFamily="IBM Plex Mono, monospace"
            >
              {node.sub}
            </text>
          </g>
        ))}
      </svg>
    </figure>
  );
}
