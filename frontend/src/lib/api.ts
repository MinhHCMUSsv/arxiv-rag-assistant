import type {
  BenchmarkResponse,
  ChatMessage,
  ChatResponse,
  Citation,
  CompareResponse,
  CorpusResponse,
  HealthResponse,
  TraceStep,
} from "./types";

const API_BASE = (import.meta.env.VITE_API_BASE_URL || "").replace(/\/$/, "");

function apiUrl(path: string): string {
  return `${API_BASE}${path}`;
}

export async function fetchHealth(): Promise<HealthResponse> {
  const res = await fetch(apiUrl("/api/health"));
  if (!res.ok) throw new Error(`Health check failed (${res.status})`);
  return res.json();
}

export async function fetchPapers(params?: {
  category?: string;
  year?: number;
  q?: string;
}): Promise<CorpusResponse> {
  const qs = new URLSearchParams();
  if (params?.category) qs.set("category", params.category);
  if (params?.year) qs.set("year", String(params.year));
  if (params?.q) qs.set("q", params.q);
  const suffix = qs.toString() ? `?${qs.toString()}` : "";
  const res = await fetch(apiUrl(`/api/papers${suffix}`));
  if (!res.ok) throw new Error(`Failed to fetch papers (${res.status})`);
  return res.json();
}

export async function fetchBenchmark(): Promise<BenchmarkResponse> {
  const res = await fetch(apiUrl("/api/benchmark"));
  if (!res.ok) throw new Error(`Failed to fetch benchmark (${res.status})`);
  return res.json();
}

export async function runCompare(query: string, useCache = false): Promise<CompareResponse> {
  const res = await fetch(apiUrl("/api/chat/compare"), {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ query, use_cache: useCache }),
  });
  if (!res.ok) {
    const errText = await res.text();
    throw new Error(`Compare request failed (${res.status}): ${errText.slice(0, 180)}`);
  }
  return res.json();
}

export interface StreamCallbacks {
  onTraceStep: (step: TraceStep) => void;
  onCitations: (citations: Citation[]) => void;
  onToken: (text: string) => void;
  onDone: (finalResponse: ChatResponse) => void;
  onError: (message: string) => void;
}

export async function streamChat(
  params: {
    query: string;
    history: ChatMessage[];
    useCache: boolean;
  },
  callbacks: StreamCallbacks,
  signal?: AbortSignal
): Promise<void> {
  const res = await fetch(apiUrl("/api/chat/stream"), {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({
      query: params.query,
      history: params.history,
      use_cache: params.useCache,
    }),
    signal,
  });

  if (!res.ok || !res.body) {
    const detail = await res.text().catch(() => "");
    callbacks.onError(`Request failed (${res.status}) ${detail.slice(0, 160)}`);
    return;
  }

  const reader = res.body.getReader();
  const decoder = new TextDecoder("utf-8");
  let buffer = "";

  const processFrame = (rawFrame: string) => {
    const lines = rawFrame.split(/\r?\n/);
    let eventName = "message";
    const dataLines: string[] = [];
    for (const line of lines) {
      if (line.startsWith("event:")) {
        eventName = line.slice(6).trim();
      } else if (line.startsWith("data:")) {
        dataLines.push(line.slice(5).trim());
      }
    }
    if (dataLines.length === 0) return;
    const rawJson = dataLines.join("\n");
    try {
      const parsed = JSON.parse(rawJson);
      if (eventName === "trace_step") {
        callbacks.onTraceStep(parsed as TraceStep);
      } else if (eventName === "citations") {
        callbacks.onCitations((parsed.citations || []) as Citation[]);
      } else if (eventName === "token") {
        callbacks.onToken(String(parsed.text || ""));
      } else if (eventName === "done") {
        callbacks.onDone(parsed as ChatResponse);
      } else if (eventName === "error") {
        callbacks.onError(String(parsed.detail || "Unknown streaming error"));
      }
    } catch {
      // Ignore malformed trailing fragments
    }
  };

  while (true) {
    const { done, value } = await reader.read();
    if (done) break;
    buffer += decoder.decode(value, { stream: true });
    const frames = buffer.split("\n\n");
    buffer = frames.pop() || "";
    for (const frame of frames) {
      if (frame.trim()) processFrame(frame);
    }
  }
  if (buffer.trim()) {
    processFrame(buffer);
  }
}
