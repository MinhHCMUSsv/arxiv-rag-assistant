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
const STATIC_CACHE_TTL_MS = 5 * 60 * 1000; // 5 minutes for curated static corpus/benchmark data

function apiUrl(path: string): string {
  return `${API_BASE}${path}`;
}

export class ApiError extends Error {
  status: number;
  retryable: boolean;

  constructor(message: string, status: number, retryable: boolean) {
    super(message);
    this.name = "ApiError";
    this.status = status;
    this.retryable = retryable;
  }
}

function formatHttpError(status: number, detail: string, context: string): ApiError {
  const cleanDetail = detail.replace(/\s+/g, " ").trim().slice(0, 160);
  if (status === 400 || status === 422) {
    return new ApiError(
      cleanDetail
        ? `Invalid request: ${cleanDetail}`
        : `Invalid ${context} input. Use between 2 and 1,200 characters.`,
      status,
      false
    );
  }
  if (status === 429) {
    return new ApiError(
      "Free-tier rate limit reached. Wait 30–60 seconds and try again.",
      status,
      true
    );
  }
  if (status === 404) {
    return new ApiError(`Endpoint not found (${context}). Check backend configuration.`, status, false);
  }
  if (status >= 502 && status <= 504) {
    return new ApiError(
      "The backend is waking up or temporarily unavailable. Wait a few seconds and retry.",
      status,
      true
    );
  }
  if (status >= 500) {
    return new ApiError(
      `Server error (${status}) while running ${context}. Retry in a moment.`,
      status,
      true
    );
  }
  return new ApiError(
    `${context} failed (HTTP ${status})${cleanDetail ? `: ${cleanDetail}` : ""}.`,
    status,
    status >= 500
  );
}

async function fetchWithTimeout(
  url: string,
  options: RequestInit & { timeoutMs?: number } = {}
): Promise<Response> {
  const { timeoutMs = 20000, signal: externalSignal, ...init } = options;
  const controller = new AbortController();
  let timedOut = false;

  const timer = window.setTimeout(() => {
    timedOut = true;
    controller.abort();
  }, timeoutMs);

  const onExternalAbort = () => controller.abort();
  if (externalSignal) {
    if (externalSignal.aborted) {
      window.clearTimeout(timer);
      controller.abort();
    } else {
      externalSignal.addEventListener("abort", onExternalAbort, { once: true });
    }
  }

  try {
    return await fetch(url, { ...init, signal: controller.signal });
  } catch (err) {
    if (timedOut) {
      throw new ApiError(
        "Request timed out. The free-tier backend may be cold-starting — try again.",
        408,
        true
      );
    }
    if ((err as Error).name === "AbortError") {
      throw err;
    }
    throw new ApiError(
      "Cannot reach the FastAPI backend. Confirm it is running on port 8000 and retry.",
      0,
      true
    );
  } finally {
    window.clearTimeout(timer);
    if (externalSignal) {
      externalSignal.removeEventListener("abort", onExternalAbort);
    }
  }
}

interface CacheEntry<T> {
  data: T;
  expiresAt: number;
}

const responseCache = new Map<string, CacheEntry<unknown>>();
const inflightRequests = new Map<string, Promise<unknown>>();

async function cachedGet<T>(
  key: string,
  fetcher: () => Promise<T>,
  options?: { force?: boolean; ttlMs?: number; signal?: AbortSignal }
): Promise<T> {
  const { force = false, ttlMs = STATIC_CACHE_TTL_MS, signal } = options || {};

  if (!force) {
    const hit = responseCache.get(key) as CacheEntry<T> | undefined;
    if (hit && hit.expiresAt > Date.now()) {
      return hit.data;
    }
  } else {
    responseCache.delete(key);
  }

  let promise = inflightRequests.get(key) as Promise<T> | undefined;
  if (!promise) {
    promise = fetcher()
      .then((data) => {
        responseCache.set(key, { data, expiresAt: Date.now() + ttlMs });
        return data;
      })
      .finally(() => {
        inflightRequests.delete(key);
      });
    inflightRequests.set(key, promise);
  }

  if (!signal) return promise;

  // Respect caller cancellation without aborting shared inflight cache population
  return new Promise<T>((resolve, reject) => {
    if (signal.aborted) {
      reject(new DOMException("Aborted", "AbortError"));
      return;
    }
    const onAbort = () => reject(new DOMException("Aborted", "AbortError"));
    signal.addEventListener("abort", onAbort, { once: true });
    promise!.then(
      (val) => {
        signal.removeEventListener("abort", onAbort);
        resolve(val);
      },
      (err) => {
        signal.removeEventListener("abort", onAbort);
        reject(err);
      }
    );
  });
}

export async function fetchHealth(
  signal?: AbortSignal,
  options?: { force?: boolean }
): Promise<HealthResponse> {
  return cachedGet(
    "health",
    async () => {
      const res = await fetchWithTimeout(apiUrl("/api/health"), { timeoutMs: 12000 });
      if (!res.ok) {
        throw formatHttpError(res.status, await res.text().catch(() => ""), "health check");
      }
      return res.json();
    },
    { force: options?.force, ttlMs: 60 * 1000, signal }
  );
}

export async function fetchPapers(
  params?: {
    category?: string;
    year?: number;
    q?: string;
  },
  signal?: AbortSignal,
  options?: { force?: boolean }
): Promise<CorpusResponse> {
  const qs = new URLSearchParams();
  if (params?.category) qs.set("category", params.category);
  if (params?.year) qs.set("year", String(params.year));
  if (params?.q) qs.set("q", params.q);
  const suffix = qs.toString() ? `?${qs.toString()}` : "";
  return cachedGet(
    `papers:${suffix}`,
    async () => {
      const res = await fetchWithTimeout(apiUrl(`/api/papers${suffix}`), { timeoutMs: 15000 });
      if (!res.ok) {
        throw formatHttpError(res.status, await res.text().catch(() => ""), "corpus catalog");
      }
      return res.json();
    },
    { force: options?.force, signal }
  );
}

export async function fetchBenchmark(
  signal?: AbortSignal,
  options?: { force?: boolean }
): Promise<BenchmarkResponse> {
  return cachedGet(
    "benchmark",
    async () => {
      const res = await fetchWithTimeout(apiUrl("/api/benchmark"), { timeoutMs: 15000 });
      if (!res.ok) {
        throw formatHttpError(res.status, await res.text().catch(() => ""), "benchmark metrics");
      }
      return res.json();
    },
    { force: options?.force, signal }
  );
}

export async function runCompare(
  query: string,
  useCache = false,
  signal?: AbortSignal
): Promise<CompareResponse> {
  const res = await fetchWithTimeout(apiUrl("/api/chat/compare"), {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ query, use_cache: useCache }),
    timeoutMs: 90000,
    signal,
  });
  if (!res.ok) {
    throw formatHttpError(res.status, await res.text().catch(() => ""), "comparison");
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
  let res: Response;
  try {
    res = await fetch(apiUrl("/api/chat/stream"), {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        query: params.query,
        history: params.history,
        use_cache: params.useCache,
      }),
      signal,
    });
  } catch (err) {
    if ((err as Error).name === "AbortError") {
      throw err;
    }
    callbacks.onError(
      "Cannot reach the FastAPI backend. Confirm it is running on port 8000 and retry."
    );
    return;
  }

  if (!res.ok || !res.body) {
    const detail = await res.text().catch(() => "");
    const apiErr = formatHttpError(res.status, detail, "chat stream");
    callbacks.onError(apiErr.message);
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
        callbacks.onError(String(parsed.detail || "Streaming failed on the server."));
      }
    } catch {
      // Ignore malformed trailing fragments
    }
  };

  try {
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
  } finally {
    reader.releaseLock();
  }
}
