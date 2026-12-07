import React, { useState } from 'react';
import {
  ArrowRight,
  CheckCircle2,
  AlertTriangle,
  ShieldAlert,
  Zap,
  Code2,
  X,
  RefreshCw,
} from 'lucide-react';
import { PRESET_PROMPTS, type PresetPrompt } from '../data/presets';
import { ExampleQuery, PathId } from '../types';
import { DagCanvas } from './DagCanvas';

interface LiveRouterScreenProps {
  selectedQuery: ExampleQuery;
  customQueryText: string;
  onCustomQueryChange: (text: string) => void;
  onSelectExample: (preset: PresetPrompt) => void;
  onRunCustomQuery: () => void;
  visibleStepCount: number;
  isStreaming: boolean;
  apiConnected?: boolean;
  recentTraces?: Array<Record<string, unknown>>;
  onSelectTrace?: (trace: Record<string, unknown>) => void;
  onRefreshTraces?: () => void;
}

const PATH_BADGE: Record<PathId, { label: string; color: string; bg: string; border: string }> = {
  A: { label: 'PATH A · SMALL (20B)', color: '#34A87A', bg: '#34A87A14', border: '#34A87A44' },
  B: { label: 'PATH B · RAG + LARGE (120B)', color: '#4B83E8', bg: '#4B83E814', border: '#4B83E844' },
  C: { label: 'PATH C · TOOLS + VERIFIER', color: '#D99126', bg: '#D9912614', border: '#D9912644' },
  CACHE: { label: 'CACHE HIT · EXACT', color: '#3D9CA8', bg: '#3D9CA814', border: '#3D9CA844' },
};

export const LiveRouterScreen: React.FC<LiveRouterScreenProps> = ({
  selectedQuery,
  customQueryText,
  onCustomQueryChange,
  onSelectExample,
  onRunCustomQuery,
  visibleStepCount,
  isStreaming,
  apiConnected = false,
  recentTraces = [],
  onSelectTrace,
  onRefreshTraces,
}) => {
  const [showRawTrace, setShowRawTrace] = useState(false);

  const badge = PATH_BADGE[selectedQuery.final_path];
  const savedUsd = Math.max(0, selectedQuery.baseline_cost_usd - selectedQuery.total_cost_usd);
  const savedPct =
    selectedQuery.baseline_cost_usd > 0
      ? Math.round((savedUsd / selectedQuery.baseline_cost_usd) * 100)
      : 0;
  const costPer1k = selectedQuery.total_cost_usd * 1000;

  const scores = [
    { key: 'reasoning_depth', label: 'Reasoning depth', val: selectedQuery.tier0.reasoning_depth },
    { key: 'needs_retrieval', label: 'Needs retrieval', val: selectedQuery.tier0.needs_retrieval },
    { key: 'needs_tool', label: 'Needs tool', val: selectedQuery.tier0.needs_tool },
    { key: 'domain_risk', label: 'Domain risk', val: selectedQuery.tier0.domain_risk },
    { key: 'uncertainty', label: 'Uncertainty', val: selectedQuery.tier0.uncertainty },
  ];

  const isDone = visibleStepCount >= selectedQuery.steps.length;

  return (
    <div className="space-y-4">
      {/* Main 3-Column Grid */}
      <div className="grid grid-cols-1 lg:grid-cols-12 gap-4 items-start">
        {/* LEFT COLUMN (28% -> 3/12) */}
        <section className="lg:col-span-3 rounded-md border border-[#222834] bg-[#101319] p-4 space-y-4">
          <div className="flex items-center justify-between">
            <h2 className="text-[12px] font-semibold uppercase tracking-wider text-[#8C95A4]">
              Query Input
            </h2>
            <span className="text-[11px] font-mono text-[#5C6472]">Zero-typing presets</span>
          </div>

          <div className="space-y-2.5">
            <textarea
              rows={4}
              value={customQueryText}
              onChange={(e) => onCustomQueryChange(e.target.value)}
              placeholder="Enter any prompt to classify and route..."
              className="w-full rounded border border-[#222834] bg-[#090B0F] px-3 py-2 text-[13px] text-[#ECEEF2] placeholder-[#5C6472] focus:outline-none focus:border-[#4B83E8] resize-none leading-relaxed"
            />
            <button
              onClick={onRunCustomQuery}
              disabled={isStreaming || !customQueryText.trim()}
              className="w-full flex items-center justify-center gap-2 rounded bg-[#ECEEF2] hover:bg-white disabled:opacity-50 text-[#090B0F] text-[13px] font-semibold py-2 px-3 transition-colors cursor-pointer"
            >
              <span>{isStreaming ? 'Streaming Trace...' : 'Run Route'}</span>
              <ArrowRight className="w-3.5 h-3.5" />
            </button>
          </div>

          <div className="pt-2 border-t border-[#222834]">
            <div className="text-[11px] font-medium text-[#8C95A4] mb-2">
              8 One-Click Benchmark & Edge Presets
            </div>
            <div className="flex lg:grid lg:grid-cols-2 gap-1.5 overflow-x-auto pb-1 lg:pb-0">
              {PRESET_PROMPTS.map((ex) => {
                const active = selectedQuery.query === ex.query;
                return (
                  <button
                    key={ex.id}
                    onClick={() => onSelectExample(ex)}
                    className={`shrink-0 text-left px-2.5 py-1.5 rounded border text-[12px] transition-colors cursor-pointer ${
                      active
                        ? 'bg-[#161B24] border-[#4B83E8] text-[#ECEEF2] font-medium'
                        : 'bg-[#090B0F] border-[#222834] text-[#8C95A4] hover:border-[#2E3646] hover:text-[#ECEEF2]'
                    }`}
                  >
                    <div className="truncate">{ex.tag}</div>
                  </button>
                );
              })}
            </div>
          </div>

          <div className="pt-2 border-t border-[#222834] space-y-2">
            <div className="flex items-center justify-between">
              <span className="text-[11px] font-semibold uppercase tracking-wider text-[#8C95A4]">
                Recent App Traces ({recentTraces.length})
              </span>
              {apiConnected && onRefreshTraces && (
                <button
                  type="button"
                  onClick={onRefreshTraces}
                  className="text-[#8C95A4] hover:text-[#ECEEF2] cursor-pointer"
                  title="Refresh traces from ~/.neuroroute/traces.db"
                >
                  <RefreshCw className="w-3.5 h-3.5" />
                </button>
              )}
            </div>
            {recentTraces.length === 0 ? (
              <div className="text-[11px] font-mono text-[#5C6472]">
                {apiConnected ? 'No stored traces yet.' : 'Connect Local API to load recent traces.'}
              </div>
            ) : (
              <div className="space-y-1.5 max-h-48 overflow-y-auto pr-1">
                {recentTraces.map((tr) => {
                  const tid = String(tr.trace_id ?? '');
                  const p = String(tr.path_taken ?? 'A');
                  const active = selectedQuery.id === tid;
                  return (
                    <button
                      key={tid}
                      type="button"
                      onClick={() => onSelectTrace?.(tr)}
                      className={`w-full text-left px-2.5 py-1.5 rounded border text-[11px] transition-colors cursor-pointer ${
                        active
                          ? 'bg-[#161B24] border-[#4B83E8] text-[#ECEEF2]'
                          : 'bg-[#090B0F] border-[#222834] text-[#8C95A4] hover:border-[#2E3646] hover:text-[#ECEEF2]'
                      }`}
                    >
                      <div className="flex items-center justify-between font-mono text-[10px]">
                        <span className="text-[#34A87A]">Path {p}</span>
                        <span>{Math.round(Number(tr.total_latency_ms ?? 0))} ms</span>
                      </div>
                      <div className="truncate mt-0.5">{String(tr.query ?? '')}</div>
                    </button>
                  );
                })}
              </div>
            )}
          </div>
        </section>

        {/* CENTER COLUMN (44% -> 5/12) */}
        <section className="lg:col-span-5 space-y-3 lg:sticky lg:top-4 lg:self-start">
          <DagCanvas
            queryData={selectedQuery}
            visibleStepCount={visibleStepCount}
            isStreaming={isStreaming}
          />
          {selectedQuery.escalated && isDone && selectedQuery.escalation && (
            <div className="rounded-md border border-[#D94A4A]/40 bg-[#D94A4A]/10 px-3.5 py-2.5 flex items-start gap-2.5 text-[12px]">
              <AlertTriangle className="w-4 h-4 text-[#D94A4A] shrink-0 mt-0.5" />
              <div className="space-y-0.5">
                <div className="font-medium text-[#ECEEF2]">
                  Confidence-Triggered Escalation ({selectedQuery.escalation.from} →{' '}
                  {selectedQuery.escalation.to})
                </div>
                <div className="text-[#8C95A4]">
                  {selectedQuery.escalation.reason} · Extra cost:{' '}
                  <span className="font-mono text-[#ECEEF2]">
                    +${selectedQuery.escalation.extra_cost_usd.toFixed(6)}
                  </span>{' '}
                  (+{selectedQuery.escalation.extra_ms} ms)
                </div>
              </div>
            </div>
          )}
        </section>

        {/* RIGHT COLUMN (28% -> 4/12) */}
        <section className="lg:col-span-4 rounded-md border border-[#222834] bg-[#101319] p-4 space-y-4">
          {/* Tier 0 Score Vector */}
          <div>
            <div className="flex items-center justify-between mb-2.5">
              <h2 className="text-[12px] font-semibold uppercase tracking-wider text-[#8C95A4]">
                Tier 0 Score Vector
              </h2>
              <span className="text-[11px] font-mono text-[#34A87A]">
                {selectedQuery.tier0.inference_ms.toFixed(1)} ms local
              </span>
            </div>
            <div className="space-y-2">
              {scores.map((s) => {
                const pct = Math.round(s.val * 100);
                const barColor =
                  s.key === 'domain_risk' && s.val >= 0.6
                    ? '#D94A4A'
                    : s.val >= 0.5
                      ? '#D99126'
                      : '#4B83E8';
                return (
                  <div key={s.key} className="space-y-1">
                    <div className="flex justify-between text-[11px]">
                      <span className="text-[#8C95A4]">{s.label}</span>
                      <span className="font-mono text-[#ECEEF2]">{s.val.toFixed(2)}</span>
                    </div>
                    <div className="h-1.5 w-full rounded-sm bg-[#1A202C] overflow-hidden">
                      <div
                        className="h-full rounded-sm transition-all duration-300"
                        style={{ width: `${pct}%`, backgroundColor: barColor }}
                      />
                    </div>
                  </div>
                );
              })}
            </div>
          </div>

          {/* Chosen Path & Answer */}
          <div className="pt-3 border-t border-[#222834] space-y-3">
            <div className="flex items-center justify-between gap-2">
              <span
                style={{
                  color: badge.color,
                  backgroundColor: badge.bg,
                  borderColor: badge.border,
                }}
                className="text-[11px] font-mono font-medium px-2 py-0.5 rounded border"
              >
                {badge.label}
              </span>
              <span className="inline-flex items-center gap-1 text-[11px] font-mono text-[#ECEEF2] bg-[#161B24] border border-[#222834] px-2 py-0.5 rounded">
                {selectedQuery.category === 'injection' ? (
                  <ShieldAlert className="w-3 h-3 text-[#D94A4A]" />
                ) : (
                  <CheckCircle2 className="w-3 h-3 text-[#34A87A]" />
                )}
                Conf: {selectedQuery.confidence.toFixed(2)}
              </span>
            </div>

            <div className="rounded border border-[#222834] bg-[#090B0F] p-3 max-h-[340px] overflow-y-auto">
              <div className="text-[11px] font-mono uppercase text-[#5C6472] mb-1.5">
                Final Output
              </div>
              {selectedQuery.answer || isDone ? (
                <p className="text-[13px] text-[#ECEEF2] leading-relaxed whitespace-pre-wrap">
                  {selectedQuery.answer.replace(/\*\*/g, '')}
                  {!isDone && (
                    <span className="inline-block w-1.5 h-3.5 ml-0.5 align-middle bg-[#4B83E8] animate-pulse" />
                  )}
                </p>
              ) : (
                <p className="text-[13px] text-[#5C6472] font-mono">
                  Executing node {Math.min(visibleStepCount + 1, selectedQuery.steps.length)} of{' '}
                  {selectedQuery.steps.length}...
                </p>
              )}
            </div>

            <div className="text-[11px] text-[#8C95A4] space-y-1">
              <div className="flex justify-between">
                <span>Agreement / Grounding:</span>
                <span className="text-[#ECEEF2] font-mono">{selectedQuery.self_consistency}</span>
              </div>
              <div className="flex justify-between">
                <span>Hedging / Safety:</span>
                <span className="text-[#ECEEF2] font-mono">{selectedQuery.hedging}</span>
              </div>
              {selectedQuery.verifier_note && (
                <div className="pt-1 text-[11px] text-[#8C95A4] border-t border-[#222834]/60">
                  {selectedQuery.verifier_note}
                </div>
              )}
            </div>

            <button
              onClick={() => setShowRawTrace(true)}
              className="w-full flex items-center justify-center gap-1.5 py-1.5 rounded border border-[#222834] bg-[#161B24] hover:border-[#2E3646] text-[12px] font-mono text-[#8C95A4] hover:text-[#ECEEF2] transition-colors cursor-pointer"
            >
              <Code2 className="w-3.5 h-3.5" />
              <span>Inspect JSON Trace</span>
            </button>
          </div>
        </section>
      </div>

      {/* BOTTOM TELEMETRY STRIP */}
      <section className="rounded-md border border-[#222834] bg-[#101319] px-4 py-3">
        <div className="grid grid-cols-2 sm:grid-cols-3 lg:grid-cols-5 gap-4 items-center">
          <div>
            <div className="text-[11px] text-[#5C6472] uppercase tracking-wider">End-to-End Latency</div>
            <div className="text-[15px] font-mono font-semibold text-[#ECEEF2]">
              {selectedQuery.total_latency_ms} ms{' '}
              {selectedQuery.baseline_latency_ms > 0 && (
                <span className="text-[11px] font-normal text-[#8C95A4]">
                  (vs {selectedQuery.baseline_latency_ms} ms)
                </span>
              )}
            </div>
          </div>

          <div>
            <div className="text-[11px] text-[#5C6472] uppercase tracking-wider">Tokens (In / Out)</div>
            <div className="text-[15px] font-mono font-semibold text-[#ECEEF2]">
              {selectedQuery.total_tokens_in} / {selectedQuery.total_tokens_out}
            </div>
          </div>

          <div>
            <div className="text-[11px] text-[#5C6472] uppercase tracking-wider">Query Cost (List Price)</div>
            <div className="text-[15px] font-mono font-semibold text-[#ECEEF2]">
              ${selectedQuery.total_cost_usd.toFixed(6)}
            </div>
          </div>

          <div>
            <div className="text-[11px] text-[#5C6472] uppercase tracking-wider">Cost / 1k Queries</div>
            <div className="text-[15px] font-mono font-semibold text-[#ECEEF2]">
              ${costPer1k.toFixed(3)}
            </div>
          </div>

          <div className="col-span-2 sm:col-span-1">
            <div className="text-[11px] text-[#5C6472] uppercase tracking-wider">Saved vs Always-Large</div>
            {selectedQuery.baseline_cost_usd > 0 ? (
              <div className="text-[15px] font-mono font-semibold text-[#34A87A] flex items-center gap-1.5">
                <Zap className="w-3.5 h-3.5" />
                <span>{savedPct}%</span>
                <span className="text-[11px] font-normal text-[#8C95A4]">
                  (${savedUsd.toFixed(6)})
                </span>
              </div>
            ) : (
              <div className="text-[13px] font-mono text-[#8C95A4]">
                See Benchmark tab (n=50)
              </div>
            )}
          </div>
        </div>
      </section>

      {/* Raw JSON Trace Modal */}
      {showRawTrace && (
        <div className="fixed inset-0 z-50 bg-black/70 flex items-center justify-center p-4">
          <div className="w-full max-w-2xl rounded-md border border-[#2E3646] bg-[#101319] overflow-hidden">
            <div className="flex items-center justify-between px-4 py-3 border-b border-[#222834]">
              <span className="text-[13px] font-mono font-semibold text-[#ECEEF2]">
                SQLite Trace · {selectedQuery.id}
              </span>
              <button
                onClick={() => setShowRawTrace(false)}
                className="text-[#8C95A4] hover:text-[#ECEEF2] cursor-pointer"
              >
                <X className="w-4 h-4" />
              </button>
            </div>
            <pre className="p-4 text-[11px] font-mono text-[#8C95A4] overflow-auto max-h-[65vh]">
              {JSON.stringify(selectedQuery, null, 2)}
            </pre>
          </div>
        </div>
      )}
    </div>
  );
};
