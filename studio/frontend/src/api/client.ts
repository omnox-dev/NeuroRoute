import type { PolicyThresholds } from '../types';

export const DEFAULT_API_URL =
  typeof window !== 'undefined' && window.location.port && window.location.port !== '5173'
    ? window.location.origin
    : 'http://127.0.0.1:4000';
const API_URL_KEY = 'nr_api_url';
const BEARER_TOKEN_KEY = 'nr_bearer_token';

export interface HealthResponse {
  status: string;
  version?: string;
  pipelines?: string[];
}

export interface GraphNodeConfig {
  id: string;
  type:
    | 'cache'
    | 'guardrail'
    | 'tier0_classifier'
    | 'llm'
    | 'confidence_gate'
    | 'retrieve'
    | 'tool'
    | 'verifier';
  config: Record<string, unknown>;
}

export interface GraphEdgeConfig {
  from: string;
  to: string;
  when: string;
}

export interface PipelineConfig {
  entry: string;
  nodes: GraphNodeConfig[];
  edges: GraphEdgeConfig[];
}

export interface GraphConfig {
  version: string;
  defaults: {
    max_hops: number;
    max_escalations: number;
    timeout_ms: number;
    confidence_threshold: number;
  };
  pipelines: Record<string, PipelineConfig>;
}

export interface ScanResponse {
  root?: string;
  nodes: Array<{
    id: string;
    type?: string;
    position: { x: number; y: number };
    data: Record<string, unknown>;
  }>;
  edges: Array<{
    id: string;
    source: string;
    target: string;
    label?: string;
    [key: string]: unknown;
  }>;
  detected_routes?: Array<Record<string, unknown>>;
  detected_sdks?: Array<Record<string, unknown>>;
}

export interface SimulationResult {
  path_mix: Record<string, number>;
  est_cost_saved_pct: number;
  est_p50_ms: number;
  total_queries?: number;
  [key: string]: unknown;
}

export interface BenchmarkSummaryResponse {
  status?: string;
  [key: string]: unknown;
}

export class ApiError extends Error {
  status: number;

  constructor(status: number, message: string) {
    super(message);
    this.name = 'ApiError';
    this.status = status;
  }
}

export function getApiUrl(): string {
  try {
    const saved = window.localStorage.getItem(API_URL_KEY);
    if (saved && saved.trim()) {
      return saved.trim().replace(/\/+$/, '');
    }
  } catch {
    // Ignore storage errors outside browser context.
  }
  return DEFAULT_API_URL;
}

export function setApiUrl(url: string): void {
  try {
    window.localStorage.setItem(API_URL_KEY, url.trim().replace(/\/+$/, ''));
  } catch {
    // Ignore storage errors.
  }
}

export function getBearerToken(): string {
  try {
    return window.localStorage.getItem(BEARER_TOKEN_KEY)?.trim() ?? '';
  } catch {
    return '';
  }
}

export function setBearerToken(token: string): void {
  try {
    window.localStorage.setItem(BEARER_TOKEN_KEY, token.trim());
  } catch {
    // Ignore storage errors.
  }
}

function buildHeaders(extra?: HeadersInit, hasJsonBody = false): Headers {
  const headers = new Headers(extra);
  if (hasJsonBody && !headers.has('Content-Type')) {
    headers.set('Content-Type', 'application/json');
  }
  const token = getBearerToken();
  if (token && !headers.has('Authorization')) {
    headers.set('Authorization', `Bearer ${token}`);
  }
  return headers;
}

async function apiFetch<T>(path: string, init: RequestInit = {}): Promise<T> {
  const url = `${getApiUrl()}${path.startsWith('/') ? path : `/${path}`}`;
  const hasJsonBody = typeof init.body === 'string';
  const resp = await fetch(url, {
    ...init,
    headers: buildHeaders(init.headers, hasJsonBody),
  });

  if (!resp.ok) {
    let detail = resp.statusText || `HTTP ${resp.status}`;
    try {
      const errBody = await resp.json();
      if (errBody && typeof errBody.detail === 'string') {
        detail = errBody.detail;
      }
    } catch {
      // Fallback to text/statusText if response is not JSON.
    }
    throw new ApiError(resp.status, detail);
  }

  return (await resp.json()) as T;
}

export async function checkHealth(): Promise<HealthResponse> {
  return apiFetch<HealthResponse>('/health', { method: 'GET' });
}

export async function scanRepo(path: string): Promise<ScanResponse> {
  const qs = new URLSearchParams({ path });
  return apiFetch<ScanResponse>(`/scan?${qs.toString()}`, { method: 'GET' });
}

export async function getGraph(): Promise<GraphConfig> {
  return apiFetch<GraphConfig>('/graph', { method: 'GET' });
}

export async function saveGraph(graph: GraphConfig): Promise<Record<string, unknown>> {
  return apiFetch<Record<string, unknown>>('/graph', {
    method: 'POST',
    body: JSON.stringify(graph),
  });
}

export async function simulatePolicy(
  thresholds: PolicyThresholds
): Promise<SimulationResult> {
  return apiFetch<SimulationResult>('/simulate', {
    method: 'POST',
    body: JSON.stringify(thresholds),
  });
}

export async function getBenchmarkResults(): Promise<BenchmarkSummaryResponse> {
  return apiFetch<BenchmarkSummaryResponse>('/benchmark/results', {
    method: 'GET',
  });
}

export async function getTraces(limit = 50): Promise<Array<Record<string, unknown>>> {
  const qs = new URLSearchParams({ limit: String(limit) });
  const res = await apiFetch<
    Array<Record<string, unknown>> | { traces?: Array<Record<string, unknown>> }
  >(`/traces?${qs.toString()}`, {
    method: 'GET',
  });
  return Array.isArray(res) ? res : (res.traces ?? []);
}

export async function streamRoute(
  query: string,
  onEvent: (type: string, data: Record<string, unknown>) => void,
  options: { pipeline?: string; signal?: AbortSignal } = {}
): Promise<void> {
  const qs = new URLSearchParams({
    q: query,
    pipeline: options.pipeline ?? 'auto',
  });
  const url = `${getApiUrl()}/route/stream?${qs.toString()}`;
  const headers = buildHeaders({ Accept: 'text/event-stream' }, false);

  const resp = await fetch(url, {
    method: 'GET',
    headers,
    signal: options.signal,
  });

  if (!resp.ok) {
    let detail = resp.statusText || `HTTP ${resp.status}`;
    try {
      const errBody = await resp.json();
      if (errBody && typeof errBody.detail === 'string') {
        detail = errBody.detail;
      }
    } catch {
      // Ignore parse error.
    }
    throw new ApiError(resp.status, detail);
  }

  if (!resp.body) {
    throw new Error('Streaming response body is unavailable.');
  }

  const reader = resp.body.getReader();
  const decoder = new TextDecoder('utf-8');
  let buffer = '';

  const dispatchFrame = (rawFrame: string) => {
    const lines = rawFrame.split(/\r?\n/);
    let eventType = 'message';
    const dataLines: string[] = [];

    for (const line of lines) {
      if (!line || line.startsWith(':')) {
        continue;
      }
      if (line.startsWith('event:')) {
        eventType = line.slice(6).trim() || 'message';
      } else if (line.startsWith('data:')) {
        dataLines.push(line.slice(5).trimStart());
      }
    }

    if (dataLines.length === 0) {
      return;
    }

    const rawData = dataLines.join('\n');
    try {
      const parsed = JSON.parse(rawData) as Record<string, unknown>;
      onEvent(eventType, parsed);
    } catch {
      onEvent(eventType, { raw: rawData });
    }
  };

  while (true) {
    const { done, value } = await reader.read();
    if (done) {
      break;
    }
    buffer += decoder.decode(value, { stream: true });
    const frames = buffer.split(/\r?\n\r?\n/);
    buffer = frames.pop() ?? '';
    for (const frame of frames) {
      if (frame.trim()) {
        dispatchFrame(frame);
      }
    }
  }

  if (buffer.trim()) {
    dispatchFrame(buffer);
  }
}
