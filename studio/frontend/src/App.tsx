import { useCallback, useEffect, useRef, useState } from 'react';
import { checkHealth, getTraces, streamRoute } from './api/client';
import { Navbar, TabId } from './components/Navbar';
import { LiveRouterScreen } from './components/LiveRouterScreen';
import { InsightsScreen } from './components/InsightsScreen';
import { PRESET_PROMPTS, type PresetPrompt } from './data/presets';
import { ExampleQuery, PathId, TraceNodeStep } from './types';

function formatNodeLabel(nodeId: string, nodeType: string): string {
  const idMap: Record<string, string> = {
    cache_1: 'Exact Cache',
    guard_1: 'Injection & PII Guard',
    tier0_1: 'Tier 0 Classifier',
    llm_a: 'Small LLM (Path A)',
    gate_a: 'Confidence Gate',
    ret_b: 'BM25 Retrieval',
    llm_b: 'Large LLM (Path B)',
    tool_c: 'Python AST Sandbox',
    llm_c: 'Large LLM (Path C)',
    ver_c: 'Independent Verifier',
  };
  return idMap[nodeId] ?? (nodeType ? `${nodeType} (${nodeId})` : nodeId);
}

function mapPath(raw: unknown): PathId {
  const s = String(raw ?? '').toUpperCase();
  if (s === 'CACHE' || s === 'CACHE_HIT') return 'CACHE';
  if (s.includes('B')) return 'B';
  if (s.includes('C')) return 'C';
  return 'A';
}

const EMPTY_LIVE_QUERY: ExampleQuery = {
  id: 'ready',
  tag: 'Ready',
  category: 'easy',
  query: PRESET_PROMPTS[0].query,
  tier0: {
    reasoning_depth: 0,
    needs_retrieval: 0,
    needs_tool: 0,
    domain_risk: 0,
    uncertainty: 0,
    inference_ms: 0,
  },
  initial_path: 'A',
  final_path: 'A',
  escalated: false,
  steps: [],
  answer: 'Ready. Connect Local API (top-right) and click Run Route or any preset to stream live execution.',
  confidence: 0,
  self_consistency: '—',
  hedging: '—',
  total_latency_ms: 0,
  total_tokens_in: 0,
  total_tokens_out: 0,
  total_cost_usd: 0,
  baseline_cost_usd: 0,
  baseline_latency_ms: 0,
};

export function App() {
  const [activeTab, setActiveTab] = useState<TabId>('router');
  const [apiConnected, setApiConnected] = useState(false);
  const [apiLatencyMs, setApiLatencyMs] = useState<number | null>(null);
  const [selectedQuery, setSelectedQuery] = useState<ExampleQuery>(EMPTY_LIVE_QUERY);
  const [customQueryText, setCustomQueryText] = useState(PRESET_PROMPTS[0].query);
  const [recentTraces, setRecentTraces] = useState<Array<Record<string, unknown>>>([]);
  const [visibleStepCount, setVisibleStepCount] = useState<number>(0);
  const [isStreaming, setIsStreaming] = useState(false);

  const timerRef = useRef<number | null>(null);
  const abortRef = useRef<AbortController | null>(null);

  const refreshHealth = useCallback(() => {
    const t0 = performance.now();
    checkHealth()
      .then((res) => {
        if (res.status === 'ok') {
          setApiConnected(true);
          setApiLatencyMs(Math.max(1, Math.round(performance.now() - t0)));
        } else {
          setApiConnected(false);
          setApiLatencyMs(null);
        }
      })
      .catch(() => {
        setApiConnected(false);
        setApiLatencyMs(null);
      });
  }, []);

  useEffect(() => {
    refreshHealth();
    return () => {
      if (timerRef.current) window.clearInterval(timerRef.current);
      if (abortRef.current) abortRef.current.abort();
    };
  }, [refreshHealth]);

  const refreshTraces = useCallback(async () => {
    if (!apiConnected) return;
    try {
      const res = await getTraces(25);
      const list = Array.isArray(res)
        ? res
        : ((res as unknown as { traces?: Array<Record<string, unknown>> })?.traces ?? []);
      setRecentTraces(list);
    } catch {
      // Ignore if unauthorized/offline
    }
  }, [apiConnected]);

  useEffect(() => {
    if (apiConnected) {
      void refreshTraces();
    } else {
      setRecentTraces([]);
    }
  }, [apiConnected, refreshTraces]);

  const runLiveQuery = async (queryText: string) => {
    const trimmed = queryText.trim();
    if (!trimmed) return;

    if (!apiConnected) {
      setSelectedQuery({
        ...EMPTY_LIVE_QUERY,
        query: trimmed,
        answer: 'Backend not connected. Start uvicorn and paste your nr_local_... token in Connect Local API to execute live.',
      });
      setCustomQueryText(trimmed);
      setVisibleStepCount(0);
      setIsStreaming(false);
      return;
    }

    if (timerRef.current) window.clearInterval(timerRef.current);
    if (abortRef.current) abortRef.current.abort();
    const controller = new AbortController();
    abortRef.current = controller;

    const liveBase: ExampleQuery = {
      ...EMPTY_LIVE_QUERY,
      id: `live-${Date.now()}`,
      tag: 'LIVE SSE',
      query: trimmed,
      steps: [],
      escalated: false,
      escalation: undefined,
      answer: '',
      total_cost_usd: 0,
      baseline_cost_usd: 0,
      baseline_latency_ms: 0,
      self_consistency: 'Pending',
      hedging: 'Pending',
      verifier_note: undefined,
    };
    setSelectedQuery(liveBase);
    setCustomQueryText(trimmed);
    setVisibleStepCount(0);
    setIsStreaming(true);

    try {
      await streamRoute(
        trimmed,
        (eventType, data) => {
          setSelectedQuery((prev) => {
            if (eventType === 'tier0') {
              const path = mapPath(data.recommended_path);
              return {
                ...prev,
                initial_path: path,
                final_path: path,
                tier0: {
                  reasoning_depth: Number(data.reasoning_depth ?? prev.tier0.reasoning_depth),
                  needs_retrieval: Number(data.needs_retrieval ?? prev.tier0.needs_retrieval),
                  needs_tool: Number(data.needs_tool ?? prev.tier0.needs_tool),
                  domain_risk: Number(data.domain_risk ?? prev.tier0.domain_risk),
                  uncertainty: Number(1 - Number(data.confidence ?? 0.5)),
                  inference_ms: Number(data.latency_ms ?? 1.0),
                },
              };
            }

            if (eventType === 'node_end') {
              const nodeId = String(data.node_id ?? `step_${prev.steps.length + 1}`);
              const nodeType = String(data.node_type ?? '');
              const modelName = data.model ? String(data.model) : undefined;
              const step: TraceNodeStep = {
                id: nodeId,
                label: formatNodeLabel(nodeId, nodeType),
                sublabel: modelName ?? nodeType,
                path: mapPath(data.path ?? prev.final_path),
                model: modelName,
                latency_ms: Math.round(Number(data.latency_ms ?? 0)),
                tokens_in: Number(data.tokens_in ?? 0),
                tokens_out: Number(data.tokens_out ?? 0),
                cost_usd: Number(data.cost_usd ?? 0),
                status:
                  data.status === 'escalated' || data.status === 'blocked' || data.status === 'cached'
                    ? data.status
                    : 'ok',
              };
              const nextSteps = [...prev.steps, step];
              setVisibleStepCount(nextSteps.length);
              return {
                ...prev,
                steps: nextSteps,
                total_tokens_in: prev.total_tokens_in + step.tokens_in,
                total_tokens_out: prev.total_tokens_out + step.tokens_out,
              };
            }

            if (eventType === 'token') {
              const delta = String(data.delta ?? '');
              if (!delta) return prev;
              return {
                ...prev,
                answer: prev.answer + delta,
              };
            }

            if (eventType === 'escalation') {
              return {
                ...prev,
                escalated: true,
                answer: '',
                escalation: {
                  from: mapPath(data.from ?? 'A'),
                  to: mapPath(data.to ?? 'B'),
                  reason: String(data.reason ?? 'Confidence below threshold'),
                  confidence: Number(data.confidence ?? 0),
                  extra_cost_usd: Number(data.wasted_cost_usd ?? 0),
                  extra_ms: Math.round(Number(data.extra_ms ?? 0)),
                },
              };
            }

            if (eventType === 'error') {
              return {
                ...prev,
                answer: `Backend stream error: ${String(data.error ?? 'Unknown error')}`,
              };
            }

            if (eventType === 'final') {
              const escCount = Number(data.escalations ?? (prev.escalated ? 1 : 0));
              const pathTaken = mapPath(data.path_taken ?? prev.final_path);
              return {
                ...prev,
                id: String(data.trace_id ?? prev.id),
                final_path: pathTaken,
                answer: String(data.answer ?? ''),
                confidence: Number(data.confidence ?? prev.confidence),
                total_cost_usd: Number(data.total_cost_usd ?? prev.total_cost_usd),
                total_latency_ms: Math.round(Number(data.total_latency_ms ?? prev.total_latency_ms)),
                total_tokens_in: Number(data.total_tokens_in ?? prev.total_tokens_in),
                total_tokens_out: Number(data.total_tokens_out ?? prev.total_tokens_out),
                self_consistency: `Path ${pathTaken} · ${prev.steps.length} nodes`,
                hedging: escCount > 0 ? `${escCount} escalation(s)` : '0 escalations',
              };
            }

            return prev;
          });
        },
        { signal: controller.signal }
      );
      setIsStreaming(false);
      void refreshTraces();
    } catch (err) {
      setIsStreaming(false);
      setSelectedQuery((prev) => ({
        ...prev,
        answer: `Live request failed: ${err instanceof Error ? err.message : String(err)}`,
      }));
    }
  };

  const handleRunCustomQuery = () => {
    void runLiveQuery(customQueryText);
  };

  const handleSelectPreset = (preset: PresetPrompt) => {
    void runLiveQuery(preset.query);
  };

  const handleSelectTrace = (raw: Record<string, unknown>) => {
    if (abortRef.current) abortRef.current.abort();
    setIsStreaming(false);
    const pathTaken = mapPath(raw.path_taken ?? 'A');
    const rawTier0 = (raw.tier0 ?? {}) as Record<string, unknown>;
    const rawSteps = Array.isArray(raw.steps) ? (raw.steps as Array<Record<string, unknown>>) : [];
    const steps: TraceNodeStep[] = rawSteps.map((s, idx) => ({
      id: String(s.node_id ?? `step_${idx + 1}`),
      label: formatNodeLabel(String(s.node_id ?? ''), String(s.node_type ?? '')),
      sublabel: String(s.model ?? s.node_type ?? ''),
      path: mapPath(
        s.node_id && String(s.node_id).endsWith('_c')
          ? 'C'
          : s.node_id && String(s.node_id).endsWith('_b')
            ? 'B'
            : pathTaken
      ),
      model: s.model ? String(s.model) : undefined,
      latency_ms: Math.round(Number(s.latency_ms ?? 0)),
      tokens_in: Number(s.tokens_in ?? 0),
      tokens_out: Number(s.tokens_out ?? 0),
      cost_usd: Number(s.cost_usd ?? 0),
      status: s.status === 'blocked' || s.status === 'escalated' || s.status === 'cached' ? s.status : 'ok',
    }));
    const queryStr = String(raw.query ?? '');
    setCustomQueryText(queryStr);
    setVisibleStepCount(steps.length);
    setSelectedQuery({
      ...EMPTY_LIVE_QUERY,
      id: String(raw.trace_id ?? `trace-${Date.now()}`),
      tag: String(raw.pipeline ?? 'TRACE').toUpperCase(),
      query: queryStr,
      tier0: {
        reasoning_depth: Number(rawTier0.reasoning_depth ?? 0),
        needs_retrieval: Number(rawTier0.needs_retrieval ?? 0),
        needs_tool: Number(rawTier0.needs_tool ?? 0),
        domain_risk: Number(rawTier0.domain_risk ?? 0),
        uncertainty: Number((1 - Number(rawTier0.confidence ?? 1)).toFixed(2)),
        inference_ms: Number(rawTier0.latency_ms ?? 0),
      },
      initial_path: pathTaken,
      final_path: pathTaken,
      escalated: Number(raw.escalations ?? 0) > 0,
      steps,
      answer: String(raw.answer ?? ''),
      confidence: Number(raw.confidence ?? 0),
      self_consistency: `Path ${pathTaken} · ${steps.length} nodes`,
      hedging: Number(raw.escalations ?? 0) > 0 ? `${raw.escalations} escalation(s)` : '0 escalations',
      total_latency_ms: Math.round(Number(raw.total_latency_ms ?? 0)),
      total_tokens_in: Number(raw.total_tokens_in ?? 0),
      total_tokens_out: Number(raw.total_tokens_out ?? 0),
      total_cost_usd: Number(raw.total_cost_usd ?? 0),
    });
  };

  return (
    <div className="min-h-screen bg-[#090B0F] text-[#ECEEF2] flex flex-col">
      <Navbar
        activeTab={activeTab}
        onTabChange={setActiveTab}
        apiConnected={apiConnected}
        apiLatencyMs={apiLatencyMs}
        onRefreshHealth={refreshHealth}
      />

      <main className="flex-1 max-w-[1440px] w-full mx-auto px-4 sm:px-6 py-5">
        {activeTab === 'router' && (
          <LiveRouterScreen
            selectedQuery={selectedQuery}
            customQueryText={customQueryText}
            onCustomQueryChange={setCustomQueryText}
            onSelectExample={handleSelectPreset}
            onRunCustomQuery={handleRunCustomQuery}
            visibleStepCount={visibleStepCount}
            isStreaming={isStreaming}
            apiConnected={apiConnected}
            recentTraces={recentTraces}
            onSelectTrace={handleSelectTrace}
            onRefreshTraces={refreshTraces}
          />
        )}
        {activeTab === 'insights' && <InsightsScreen apiConnected={apiConnected} />}
      </main>
    </div>
  );
}

export default App;
