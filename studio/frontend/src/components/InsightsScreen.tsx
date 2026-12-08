import React, { useEffect, useState } from 'react';
import { AlertCircle, RotateCcw } from 'lucide-react';
import { getBenchmarkResults, getTraces, simulatePolicy, type SimulationResult } from '../api/client';
import { DEFAULT_THRESHOLDS } from '../data/presets';
import { PolicyThresholds } from '../types';

interface InsightsScreenProps {
  apiConnected?: boolean;
}

export const InsightsScreen: React.FC<InsightsScreenProps> = ({ apiConnected = false }) => {
  const [thresholds, setThresholds] = useState<PolicyThresholds>(DEFAULT_THRESHOLDS);
  const [liveSim, setLiveSim] = useState<SimulationResult | null>(null);
  const [failures, setFailures] = useState<Record<string, string>[]>([]);
  // DEMO-ONLY: live traces state (remove after demo)
  const [liveTraces, setLiveTraces] = useState<Array<Record<string, unknown>>>([]);

  useEffect(() => {
    if (!apiConnected) {
      setLiveSim(null);
      setFailures([]);
      setLiveTraces([]);
      return;
    }
    let cancelled = false;
    getBenchmarkResults()
      .then((res) => {
        if (cancelled) return;
        const rows = Array.isArray(res?.rows) ? (res.rows as Record<string, string>[]) : [];
        setFailures(rows.filter((r) => r.correct === '0').slice(0, 6));
      })
      .catch(() => {});
    // DEMO-ONLY: fetch merged local + remote traces (remove after demo)
    getTraces(25)
      .then((rows) => {
        if (!cancelled) setLiveTraces(rows);
      })
      .catch(() => {});
    return () => {
      cancelled = true;
    };
  }, [apiConnected]);

  useEffect(() => {
    if (!apiConnected) {
      setLiveSim(null);
      return;
    }
    let cancelled = false;
    const timer = window.setTimeout(() => {
      simulatePolicy(thresholds)
        .then((res) => {
          if (!cancelled) setLiveSim(res);
        })
        .catch(() => {
          if (!cancelled) setLiveSim(null);
        });
    }, 120);
    return () => {
      cancelled = true;
      window.clearTimeout(timer);
    };
  }, [apiConnected, thresholds]);

  const sliderItems: {
    key: keyof PolicyThresholds;
    label: string;
    desc: string;
    min: number;
    max: number;
  }[] = [
    { key: 'reasoning_depth_b', label: 'reasoning_depth (A → B)', desc: 'Escalate moderate-depth queries to Path B', min: 0.2, max: 0.75 },
    { key: 'needs_retrieval_b', label: 'needs_retrieval (A → B)', desc: 'Trigger BM25 retrieval', min: 0.25, max: 0.8 },
    { key: 'needs_tool_c', label: 'needs_tool (→ C)', desc: 'Route math/code to Python AST sandbox + verifier', min: 0.25, max: 0.85 },
    { key: 'domain_risk_c', label: 'domain_risk (→ C)', desc: 'Force medical/legal/injection to Path C guardrails', min: 0.35, max: 0.9 },
    { key: 'confidence_threshold', label: 'confidence_threshold (Escalation)', desc: 'Minimum gate score before mid-flight reroute', min: 0.55, max: 0.92 },
  ];

  const pathMix = (liveSim?.path_mix ?? {}) as {
    A?: number;
    B?: number;
    C?: number;
    counts?: Record<string, number>;
  };
  const pathCounts = (pathMix.counts ?? liveSim?.path_counts ?? {}) as Record<string, number>;
  const simTotal = Math.max(1, (pathCounts.A ?? 0) + (pathCounts.B ?? 0) + (pathCounts.C ?? 0));
  const pctA = liveSim
    ? Math.round(typeof pathMix.A === 'number' ? pathMix.A : ((pathCounts.A ?? 0) / simTotal) * 100)
    : 0;
  const pctB = liveSim
    ? Math.round(typeof pathMix.B === 'number' ? pathMix.B : ((pathCounts.B ?? 0) / simTotal) * 100)
    : 0;
  const pctC = liveSim
    ? Math.round(typeof pathMix.C === 'number' ? pathMix.C : ((pathCounts.C ?? 0) / simTotal) * 100)
    : 0;
  const simCount = liveSim?.sample_size ?? liveSim?.total ?? liveSim?.total_queries ?? 0;

  return (
    <div className="space-y-5">
      <div className="grid grid-cols-1 lg:grid-cols-2 gap-4">
        <section className="rounded-md border border-[#222834] bg-[#101319] p-4 space-y-4">
          <div className="flex items-center justify-between">
            <div>
              <h2 className="text-[14px] font-semibold text-[#ECEEF2]">
                Policy Threshold Simulator
              </h2>
              <p className="text-[12px] text-[#8C95A4]">
                Re-routes stored benchmark Tier 0 features via POST /simulate (0 LLM calls)
              </p>
            </div>
            <button
              onClick={() => setThresholds(DEFAULT_THRESHOLDS)}
              className="inline-flex items-center gap-1.5 px-2.5 py-1 rounded border border-[#222834] bg-[#090B0F] hover:border-[#2E3646] text-[12px] font-mono text-[#8C95A4] hover:text-[#ECEEF2] cursor-pointer"
            >
              <RotateCcw className="w-3 h-3" />
              <span>Reset</span>
            </button>
          </div>

          <div className="space-y-3.5 pt-1">
            {sliderItems.map((item) => (
              <div key={item.key} className="space-y-1">
                <div className="flex items-center justify-between text-[12px]">
                  <span className="font-mono text-[#ECEEF2]">{item.label}</span>
                  <span className="font-mono text-[#4B83E8] font-semibold">
                    {thresholds[item.key].toFixed(2)}
                  </span>
                </div>
                <input
                  type="range"
                  min={item.min}
                  max={item.max}
                  step={0.01}
                  value={thresholds[item.key]}
                  onChange={(e) =>
                    setThresholds((prev) => ({ ...prev, [item.key]: parseFloat(e.target.value) }))
                  }
                  className="w-full"
                />
                <div className="text-[11px] text-[#5C6472]">{item.desc}</div>
              </div>
            ))}
          </div>
        </section>

        <section className="rounded-md border border-[#222834] bg-[#101319] p-4 flex flex-col justify-between space-y-4">
          <div>
            <h2 className="text-[14px] font-semibold text-[#ECEEF2]">
              Live Simulated Policy Impact
            </h2>
            <p className="text-[12px] text-[#8C95A4]">
              {liveSim
                ? `Source: ${liveSim.source} (${simCount} queries)`
                : 'Connect Local API (top-right) to run live POST /simulate.'}
            </p>
          </div>

          {liveSim ? (
            <>
              <div className="grid grid-cols-2 gap-4">
                <div className="rounded border border-[#222834] bg-[#090B0F] p-3.5">
                  <div className="text-[11px] uppercase tracking-wider text-[#8C95A4]">Est. Cost Saved</div>
                  <div className="mt-1.5 text-[28px] font-mono font-semibold text-[#34A87A]">
                    {liveSim.est_cost_saved_pct.toFixed(1)}%
                  </div>
                </div>
                <div className="rounded border border-[#222834] bg-[#090B0F] p-3.5">
                  <div className="text-[11px] uppercase tracking-wider text-[#8C95A4]">Est. p50 Latency</div>
                  <div className="mt-1.5 text-[28px] font-mono font-semibold text-[#ECEEF2]">
                    {Math.round(liveSim.est_p50_ms)} ms
                  </div>
                </div>
              </div>

              <div className="space-y-2.5">
                <div className="text-[12px] font-medium text-[#8C95A4]">Predicted Path Mix</div>
                <div className="h-3 w-full rounded-sm overflow-hidden flex bg-[#1A202C]">
                  <div style={{ width: `${pctA}%` }} className="bg-[#34A87A]" />
                  <div style={{ width: `${pctB}%` }} className="bg-[#4B83E8]" />
                  <div style={{ width: `${pctC}%` }} className="bg-[#D99126]" />
                </div>
                <div className="grid grid-cols-3 gap-2 text-[11px] font-mono">
                  <div className="text-[#34A87A]">Path A: {pctA}%</div>
                  <div className="text-[#4B83E8]">Path B: {pctB}%</div>
                  <div className="text-[#D99126]">Path C: {pctC}%</div>
                </div>
              </div>
            </>
          ) : (
            <div className="rounded border border-[#222834] bg-[#090B0F] p-4 text-[12px] font-mono text-[#8C95A4]">
              Waiting for API connection (`POST /simulate`).
            </div>
          )}
        </section>
      </div>

      <section className="rounded-md border border-[#222834] bg-[#101319] p-4 space-y-3">
        <div>
          <h2 className="text-[14px] font-semibold text-[#ECEEF2]">
            Failure Gallery (Measured Misses from results/benchmark_latest.csv)
          </h2>
          <p className="text-[12px] text-[#8C95A4]">
            Actual queries scored 0 in the latest live benchmark run
          </p>
        </div>

        {failures.length > 0 ? (
          <div className="grid grid-cols-1 lg:grid-cols-2 gap-3">
            {failures.map((f) => (
              <div key={f.id} className="rounded border border-[#D94A4A]/30 bg-[#090B0F] p-3.5 space-y-1.5">
                <div className="flex items-center justify-between text-[11px] font-mono">
                  <span className="inline-flex items-center gap-1.5 text-[#D94A4A] font-semibold">
                    <AlertCircle className="w-3.5 h-3.5" />
                    #{f.id} · Path {f.path_taken} · {Math.round(Number(f.latency_ms ?? 0))} ms
                  </span>
                  <span className="text-[#5C6472]">{f.category}</span>
                </div>
                <div className="text-[12px] font-medium text-[#ECEEF2]">{f.query}</div>
                {f.answer && (
                  <div className="text-[11px] font-mono text-[#8C95A4] truncate">
                    Output: {f.answer}
                  </div>
                )}
              </div>
            ))}
          </div>
        ) : (
          <div className="rounded border border-[#222834] bg-[#090B0F] p-4 text-[12px] font-mono text-[#8C95A4]">
            {apiConnected ? 'No failed queries found in benchmark_latest.csv.' : 'Connect Local API to load measured misses from benchmark_latest.csv.'}
          </div>
        )}
      </section>
      {/* DEMO-ONLY: Live Traces section (remove after demo) */}
      <section className="rounded-md border border-[#222834] bg-[#101319] p-4 space-y-3">
        <div className="flex items-center justify-between">
          <div>
            <h2 className="text-[14px] font-semibold text-[#ECEEF2]">
              Live Traces (Studio + Connected App)
            </h2>
            <p className="text-[12px] text-[#8C95A4]">
              Recent routed requests from /traces ({liveTraces.length} shown)
            </p>
          </div>
          {apiConnected && (
            <button
              type="button"
              onClick={() => getTraces(25).then(setLiveTraces).catch(() => {})}
              className="inline-flex items-center gap-1.5 px-2.5 py-1 rounded border border-[#222834] text-[11px] font-mono text-[#ECEEF2] hover:bg-[#1A202C]"
            >
              <RotateCcw className="w-3 h-3" />
              Refresh
            </button>
          )}
        </div>

        {liveTraces.length > 0 ? (
          <div className="space-y-2 max-h-80 overflow-y-auto">
            {liveTraces.map((t, idx) => (
              <div
                key={String(t.trace_id ?? idx)}
                className="rounded border border-[#222834] bg-[#090B0F] p-3 space-y-1 text-[12px]"
              >
                <div className="flex items-center justify-between text-[11px] font-mono text-[#8C95A4]">
                  <span>
                    {String(t.trace_id ?? 'trace')} · Path {String(t.path_taken ?? '?')} ·{' '}
                    {String(t.final_model ?? 'model')}
                  </span>
                  <span>
                    {Math.round(Number(t.total_latency_ms ?? 0))} ms · $
                    {Number(t.total_cost_usd ?? 0).toFixed(6)}
                  </span>
                </div>
                <div className="text-[#ECEEF2] font-medium truncate">
                  {String(t.query ?? '')}
                </div>
              </div>
            ))}
          </div>
        ) : (
          <div className="rounded border border-[#222834] bg-[#090B0F] p-4 text-[12px] font-mono text-[#8C95A4]">
            {apiConnected
              ? 'No traces recorded yet.'
              : 'Connect API to load live traces.'}
          </div>
        )}
      </section>
    </div>
  );
};
