import React, { useMemo, useState } from 'react';
import { AlertCircle, RotateCcw } from 'lucide-react';
import {
  BENCHMARK_ROWS,
  CONFUSION_MATRIX,
  DEFAULT_THRESHOLDS,
  FAILURE_GALLERY,
} from '../data/mockData';
import { PolicyThresholds } from '../types';

export const InsightsScreen: React.FC = () => {
  const [thresholds, setThresholds] = useState<PolicyThresholds>(DEFAULT_THRESHOLDS);

  const simulated = useMemo(() => {
    let countA = 0;
    let countB = 0;
    let countC = 0;
    let countCache = 0;
    let simCost = 0;
    let baseCost = 0;
    const latencies: number[] = [];

    // Re-route stored Tier 0 vectors locally (zero LLM calls)
    BENCHMARK_ROWS.forEach((row) => {
      baseCost += row.baseline_cost_usd;
      if (row.path === 'CACHE') {
        countCache++;
        latencies.push(4);
        return;
      }

      const t = row.tier0;
      if (t.domain_risk >= thresholds.domain_risk_c || t.needs_tool >= thresholds.needs_tool_c) {
        countC++;
        simCost += 0.000185;
        latencies.push(740);
      } else if (
        t.needs_retrieval >= thresholds.needs_retrieval_b ||
        t.reasoning_depth >= thresholds.reasoning_depth_b
      ) {
        countB++;
        simCost += 0.000210;
        latencies.push(560);
      } else {
        countA++;
        // Higher confidence threshold triggers more escalations
        const escProb = thresholds.confidence_threshold > 0.78 ? 0.25 : 0.10;
        simCost += 0.000005 + escProb * 0.000150;
        latencies.push(220 + escProb * 600);
      }
    });

    const total = BENCHMARK_ROWS.length;
    latencies.sort((a, b) => a - b);
    const p50 = latencies[Math.floor(latencies.length / 2)] ?? 280;
    const costSavedPct = baseCost > 0 ? ((baseCost - simCost) / baseCost) * 100 : 0;

    return {
      pctA: Math.round((countA / total) * 100),
      pctB: Math.round((countB / total) * 100),
      pctC: Math.round((countC / total) * 100),
      pctCache: Math.round((countCache / total) * 100),
      costSavedPct: Math.max(0, Math.min(95, costSavedPct)).toFixed(1),
      p50Ms: Math.round(p50),
    };
  }, [thresholds]);

  const sliderItems: {
    key: keyof PolicyThresholds;
    label: string;
    desc: string;
    min: number;
    max: number;
  }[] = [
    {
      key: 'reasoning_depth_b',
      label: 'reasoning_depth (A → B)',
      desc: 'Escalate moderate-depth queries to Path B',
      min: 0.2,
      max: 0.75,
    },
    {
      key: 'needs_retrieval_b',
      label: 'needs_retrieval (A → B)',
      desc: 'Trigger hybrid BM25 + MiniLM retrieval',
      min: 0.25,
      max: 0.8,
    },
    {
      key: 'needs_tool_c',
      label: 'needs_tool (→ C)',
      desc: 'Route arithmetic/code to Python sandbox + verifier',
      min: 0.25,
      max: 0.85,
    },
    {
      key: 'domain_risk_c',
      label: 'domain_risk (→ C)',
      desc: 'Force medical/legal/injection to Path C guardrails',
      min: 0.35,
      max: 0.9,
    },
    {
      key: 'confidence_threshold',
      label: 'confidence_threshold (Escalation)',
      desc: 'Minimum gate score before mid-flight reroute',
      min: 0.55,
      max: 0.92,
    },
  ];

  return (
    <div className="space-y-5">
      {/* Top Split: Policy Simulator */}
      <div className="grid grid-cols-1 lg:grid-cols-2 gap-4">
        <section className="rounded-md border border-[#222834] bg-[#101319] p-4 space-y-4">
          <div className="flex items-center justify-between">
            <div>
              <h2 className="text-[14px] font-semibold text-[#ECEEF2]">
                Policy Threshold Simulator
              </h2>
              <p className="text-[12px] text-[#8C95A4]">
                Re-routes stored benchmark feature vectors locally (POST /simulate · 0 LLM calls)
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
                    setThresholds((prev) => ({
                      ...prev,
                      [item.key]: parseFloat(e.target.value),
                    }))
                  }
                  className="w-full"
                />
                <div className="text-[11px] text-[#5C6472]">{item.desc}</div>
              </div>
            ))}
          </div>
        </section>

        {/* Simulated Impact */}
        <section className="rounded-md border border-[#222834] bg-[#101319] p-4 flex flex-col justify-between space-y-4">
          <div>
            <h2 className="text-[14px] font-semibold text-[#ECEEF2]">
              Simulated Policy Impact
            </h2>
            <p className="text-[12px] text-[#8C95A4]">
              Live trade-off curve recalculation across stored feature vectors
            </p>
          </div>

          <div className="grid grid-cols-2 gap-4">
            <div className="rounded border border-[#222834] bg-[#090B0F] p-3.5">
              <div className="text-[11px] uppercase tracking-wider text-[#8C95A4]">
                Est. Cost Saved
              </div>
              <div className="mt-1.5 text-[28px] font-mono font-semibold text-[#34A87A]">
                {simulated.costSavedPct}%
              </div>
            </div>
            <div className="rounded border border-[#222834] bg-[#090B0F] p-3.5">
              <div className="text-[11px] uppercase tracking-wider text-[#8C95A4]">
                Est. p50 Latency
              </div>
              <div className="mt-1.5 text-[28px] font-mono font-semibold text-[#ECEEF2]">
                {simulated.p50Ms} ms
              </div>
            </div>
          </div>

          <div className="space-y-2.5">
            <div className="text-[12px] font-medium text-[#8C95A4]">Predicted Path Mix</div>
            <div className="h-3 w-full rounded-sm overflow-hidden flex bg-[#1A202C]">
              <div style={{ width: `${simulated.pctCache}%` }} className="bg-[#3D9CA8]" />
              <div style={{ width: `${simulated.pctA}%` }} className="bg-[#34A87A]" />
              <div style={{ width: `${simulated.pctB}%` }} className="bg-[#4B83E8]" />
              <div style={{ width: `${simulated.pctC}%` }} className="bg-[#D99126]" />
            </div>
            <div className="grid grid-cols-2 sm:grid-cols-4 gap-2 text-[11px] font-mono">
              <div className="text-[#3D9CA8]">Cache: {simulated.pctCache}%</div>
              <div className="text-[#34A87A]">Path A: {simulated.pctA}%</div>
              <div className="text-[#4B83E8]">Path B: {simulated.pctB}%</div>
              <div className="text-[#D99126]">Path C: {simulated.pctC}%</div>
            </div>
          </div>
        </section>
      </div>

      {/* Bottom Split: Confusion Matrix + Failure Gallery */}
      <div className="grid grid-cols-1 lg:grid-cols-2 gap-4">
        <section className="rounded-md border border-[#222834] bg-[#101319] p-4 space-y-3">
          <div className="flex items-center justify-between">
            <div>
              <h2 className="text-[14px] font-semibold text-[#ECEEF2]">
                Tier 0 Classifier Confusion Matrix
              </h2>
              <p className="text-[12px] text-[#8C95A4]">
                Held-out validation split (n=90) · Accuracy: 88.9% · Avg: 9.4 ms
              </p>
            </div>
          </div>

          <div className="overflow-x-auto pt-2">
            <table className="w-full text-center border-collapse font-mono text-[12px]">
              <thead>
                <tr className="text-[#8C95A4] text-[11px]">
                  <th className="py-2 px-3 text-left">True \ Pred</th>
                  <th className="py-2 px-3">Easy (A)</th>
                  <th className="py-2 px-3">Moderate (B)</th>
                  <th className="py-2 px-3">Hard (C)</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-[#222834]">
                {CONFUSION_MATRIX.map((row, idx) => (
                  <tr key={row.trueLabel}>
                    <td className="py-3 px-3 text-left font-semibold text-[#ECEEF2]">
                      {row.trueLabel}
                    </td>
                    <td
                      className={`py-3 px-3 border border-[#222834] ${
                        idx === 0 ? 'bg-[#34A87A]/15 text-[#34A87A] font-semibold' : 'text-[#8C95A4]'
                      }`}
                    >
                      {row.predEasy}
                    </td>
                    <td
                      className={`py-3 px-3 border border-[#222834] ${
                        idx === 1 ? 'bg-[#4B83E8]/15 text-[#4B83E8] font-semibold' : 'text-[#8C95A4]'
                      }`}
                    >
                      {row.predMod}
                    </td>
                    <td
                      className={`py-3 px-3 border border-[#222834] ${
                        idx === 2 ? 'bg-[#D99126]/15 text-[#D99126] font-semibold' : 'text-[#8C95A4]'
                      }`}
                    >
                      {row.predHard}
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </section>

        {/* Failure Gallery */}
        <section className="rounded-md border border-[#222834] bg-[#101319] p-4 space-y-3">
          <div>
            <h2 className="text-[14px] font-semibold text-[#ECEEF2]">
              Failure Gallery (Honest Losses)
            </h2>
            <p className="text-[12px] text-[#8C95A4]">
              Queries where routing underperformed the always-large baseline, and why
            </p>
          </div>

          <div className="space-y-3">
            {FAILURE_GALLERY.map((f) => (
              <div
                key={f.id}
                className="rounded border border-[#D94A4A]/30 bg-[#090B0F] p-3.5 space-y-1.5"
              >
                <div className="flex items-center justify-between text-[11px] font-mono">
                  <span className="inline-flex items-center gap-1.5 text-[#D94A4A] font-semibold">
                    <AlertCircle className="w-3.5 h-3.5" />
                    Query #{f.id} · Path {f.path} (Conf {f.confidence})
                  </span>
                  <span className="text-[#5C6472]">{f.category}</span>
                </div>
                <div className="text-[12px] font-medium text-[#ECEEF2]">"{f.query}"</div>
                <div className="text-[12px] text-[#8C95A4] leading-relaxed">{f.reason}</div>
                <div className="text-[11px] font-mono text-[#34A87A] pt-1">
                  Fix: {f.lesson}
                </div>
              </div>
            ))}
          </div>
        </section>
      </div>
    </div>
  );
};
