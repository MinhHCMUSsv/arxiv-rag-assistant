export interface SamplePrompt {
  id: string;
  category: string;
  title: string;
  query: string;
  lang?: "en" | "vi";
}

export const RESEARCH_SAMPLE_PROMPTS: SamplePrompt[] = [
  {
    id: "table-qa",
    category: "Table extraction",
    title: "RAPTOR on QuALITY and QASPER",
    query:
      "In RAPTOR's UnifiedQA-3B experiment tables, what are the QuALITY accuracy and QASPER Answer F1 scores for SBERT with RAPTOR vs without RAPTOR?",
  },
  {
    id: "cross-paper-en",
    category: "Cross-paper synthesis",
    title: "GraphRAG vs LightRAG indexing",
    query:
      "Compare how GraphRAG and LightRAG construct and query graph indexes, and why LightRAG lowers token cost.",
  },
  {
    id: "vietnamese-bilingual",
    category: "Cross-lingual query",
    title: "HippoRAG 2 trên MuSiQue và HotpotQA",
    query:
      "Theo bảng kết quả F1 của HippoRAG 2 (dùng Llama-3.3-70B-Instruct), HippoRAG 2 đạt bao nhiêu điểm trên MuSiQue, HotpotQA và điểm trung bình so với HippoRAG bản cũ?",
    lang: "vi",
  },
  {
    id: "abstention-trap",
    category: "Out-of-corpus guardrail",
    title: "DeepSeek-R1 AIME 2024",
    query:
      "What is DeepSeek-R1's exact pass@1 score on AIME 2024 and how does its GRPO reward shaping work?",
  },
];

export const COMPARE_SAMPLE_PROMPTS: SamplePrompt[] = [
  {
    id: "cmp-docling",
    category: "Cross-paper fan-out",
    title: "Docling vs MinerU parsing pipelines",
    query: "Compare Docling and MinerU as open-source PDF document parsing pipelines.",
  },
  {
    id: "cmp-table",
    category: "Table verification",
    title: "SWE-agent HumanEvalFix pass@1",
    query:
      "In SWE-agent's HumanEvalFix pass@1 table, what scores does SWE-agent w/ GPT-4 Turbo achieve on Python, JS, and Java compared to base GPT-4?",
  },
  {
    id: "cmp-trap",
    category: "Hallucination trap",
    title: "Search-R1 (not in corpus)",
    query:
      "What is Search-R1's Exact Match score on Natural Questions and HotpotQA using Qwen2.5-7B?",
  },
];
