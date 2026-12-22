export interface ChatMessage {
  role: "user" | "assistant";
  content: string;
}

export interface Citation {
  index: number;
  arxiv_id: string;
  short_name: string;
  title: string;
  year: number;
  section: string;
  section_bucket: string;
  chunk_type: string;
  page_start: number;
  page_end: number;
  snippet: string;
  score: number;
  pdf_url: string;
  table_caption: string;
}

export interface TraceStep {
  node: string;
  status: "ok" | "skipped" | "retry" | "fallback" | "abstain";
  duration_ms: number;
  summary: string;
  metadata: Record<string, unknown>;
}

export interface ChatResponse {
  answer: string;
  citations: Citation[];
  trace: TraceStep[];
  route: string;
  verdict: string;
  cache_hit: "none" | "L1" | "L2";
  total_latency_ms: number;
  model_used: string;
}

export interface NaiveResult {
  answer: string;
  citations: Citation[];
  total_latency_ms: number;
  model_used: string;
}

export interface CompareResponse {
  query: string;
  naive: NaiveResult;
  advanced: ChatResponse;
}

export interface PaperInfo {
  arxiv_id: string;
  short_name: string;
  title: string;
  year: number;
  category: "rag_retrieval" | "llm_agents" | "document_ai" | string;
  focus: string;
  authors: string[];
  abstract: string;
  abs_url: string;
  pdf_url: string;
}

export interface CorpusResponse {
  corpus_version: string;
  total_papers: number;
  categories: Record<string, number>;
  papers: PaperInfo[];
}

export interface HealthResponse {
  status: string;
  corpus_version: string;
  qdrant_connected: boolean;
  collections: Record<string, number>;
  models: Record<string, string>;
}

export interface AblationStage {
  stage_id: string;
  label: string;
  description: string;
  evaluated_items: number;
  paper_recall_at_5?: number | null;
  recall_at_5: number | null;
  mrr_at_5: number | null;
  evidence_hit_at_5?: number | null;
  table_chunk_hit_at_5?: number | null;
  table_recall_at_5: number | null;
  cross_paper_recall_at_5: number | null;
  fact_coverage: number | null;
  citation_precision: number | null;
  faithfulness: number | null;
  answer_correctness: number | null;
  abstention_accuracy: number | null;
  answerable_completion_rate: number | null;
  p50_latency_ms: number;
  p95_latency_ms: number;
}

export interface BenchmarkResponse {
  status: string;
  corpus_version: string;
  sample_size?: number;
  total_dataset_size?: number;
  dataset_status?: string;
  generated_at?: string;
  stages: AblationStage[];
  category_breakdown: Record<string, Record<string, Record<string, number | null>>>;
  notes: string;
}

export interface ConversationTurn {
  id: string;
  role: "user" | "assistant";
  content: string;
  citations?: Citation[];
  trace?: TraceStep[];
  route?: string;
  verdict?: string;
  cache_hit?: "none" | "L1" | "L2";
  total_latency_ms?: number;
  model_used?: string;
  isStreaming?: boolean;
}
