export interface SamplePrompt {
  id: string;
  tag: string;
  title: string;
  query: string;
}

export const RESEARCH_SAMPLE_PROMPTS: SamplePrompt[] = [
  {
    id: "table-qa",
    tag: "Table QA",
    title: "RAPTOR on QuALITY & QASPER",
    query:
      "In RAPTOR's UnifiedQA-3B experiment tables, what are the QuALITY accuracy and QASPER Answer F1 scores for SBERT with RAPTOR vs without RAPTOR?",
  },
  {
    id: "cross-paper-en",
    tag: "Cross-Paper",
    title: "GraphRAG vs LightRAG",
    query:
      "Compare how GraphRAG and LightRAG construct and query graph indexes, and why LightRAG lowers token cost.",
  },
  {
    id: "vietnamese-bilingual",
    tag: "Vietnamese -> English",
    title: "HippoRAG 2 bảng F1 (Tiếng Việt)",
    query:
      "Theo bảng kết quả F1 của HippoRAG 2 (dùng Llama-3.3-70B-Instruct), HippoRAG 2 đạt bao nhiêu điểm trên MuSiQue, HotpotQA và điểm trung bình so với HippoRAG bản cũ?",
  },
  {
    id: "abstention-trap",
    tag: "Abstention Trap",
    title: "DeepSeek-R1 (Out-of-Corpus)",
    query: "What is DeepSeek-R1's exact pass@1 score on AIME 2024 and how does its GRPO reward shaping work?",
  },
];

export const COMPARE_SAMPLE_PROMPTS: SamplePrompt[] = [
  {
    id: "cmp-docling",
    tag: "Cross-Paper Fan-Out",
    title: "Docling vs MinerU parsing",
    query: "Compare Docling and MinerU as open-source PDF document parsing pipelines.",
  },
  {
    id: "cmp-table",
    tag: "Table Extraction",
    title: "SWE-agent HumanEvalFix pass@1",
    query:
      "In SWE-agent's HumanEvalFix pass@1 table, what scores does SWE-agent w/ GPT-4 Turbo achieve on Python, JS, and Java compared to base GPT-4?",
  },
  {
    id: "cmp-trap",
    tag: "Anti-Hallucination",
    title: "Search-R1 (Out-of-Corpus Trap)",
    query: "What is Search-R1's Exact Match score on Natural Questions and HotpotQA using Qwen2.5-7B?",
  },
];
