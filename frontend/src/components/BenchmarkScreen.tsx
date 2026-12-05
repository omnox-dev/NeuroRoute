import React, { useState } from 'react';
import { Play, RotateCcw, Check, X as XIcon } from 'lucide-react';
import {
  ResponsiveContainer,
  ScatterChart,
  Scatter,
  XAxis,
  YAxis,
  CartesianGrid,
  Tooltip,
  BarChart,
  Bar,
  Cell,
  Legend,
} from 'recharts';
import {
  BENCHMARK_ROWS,
  BENCHMARK_SUMMARY,
  ESCALATION_CATEGORY_DATA,
  LATENCY_DIST_DATA,
  PARETO_DATA,
  PATH_MIX_DATA,
} from '../data/mockData';
import { PathId } from '../types';

interface BenchmarkScreenProps {
  onReplayQuery: (exampleId: string) => void;
}

const PATH_COLOR_MAP: Record<PathId, string> = {
  A: '#34A87A',
  B: '#4B83E8',
  C: '#D99126',
  CACHE: '#3D9CA8',
};

export const BenchmarkScreen: React.FC<BenchmarkScreenProps> = ({ onReplayQuery }) => {
  const [isRunning, setIsRunning] = useState(false);
  const [progress, setProgress] = useState(50);

  const handleRunBenchmark = () => {
    if (isRunning) return;
    setIsRunning(true);
    setProgress(0);
    let current = 0;
    const timer = setInterval(() => {
      current += 5;
      setProgress(current);
      if (current >= 50) {
        clearInterval(timer);
        setIsRunning(false);
      }
    }, 120);
  };

  return (
    <div className="space-y-5">
      {/* Header & Run Bar */}
      <div className="rounded-md border border-[#222834] bg-[#101319] p-4 flex flex-col md:flex-row md:items-center justify-between gap-4">
        <div className="space-y-1">
          <div className="flex items-center gap-2.5">
            <h1 className="text-[16px] font-semibold text-[#ECEEF2]">
              50-Query Benchmark: NeuroRoute vs Always-Large Baseline
            </h1>
            <span className="text-[11px] font-mono px-2 py-0.5 rounded border border-[#222834] bg-[#090B0F] text-[#8C95A4]">
              Isolated from train.csv
            </span>
          </div>
          <p className="text-[12px] text-[#8C95A4] font-mono">
            Pinned run: {BENCHMARK_SUMMARY.date} · Models: {BENCHMARK_SUMMARY.models}
          </p>
        </div>

        <div className="flex items-center gap-3">
          <div className="w-36 space-y-1">
            <div className="flex justify-between text-[11px] font-mono text-[#8C95A4]">
              <span>Progress</span>
              <span>{progress}/50</span>
            </div>
            <div className="h-1.5 w-full rounded-sm bg-[#1A202C] overflow-hidden">
              <div
                className="h-full bg-[#34A87A] transition-all duration-150"
                style={{ width: `${(progress / 50) * 100}%` }}
              />
            </div>
          </div>
          <button
            onClick={handleRunBenchmark}
            disabled={isRunning}
            className="flex items-center gap-1.5 rounded bg-[#ECEEF2] hover:bg-white disabled:opacity-50 text-[#090B0F] text-[13px] font-semibold px-3.5 py-2 transition-colors cursor-pointer"
          >
            <Play className="w-3.5 h-3.5 fill-current" />
            <span>{isRunning ? 'Running...' : 'Run Benchmark'}</span>
          </button>
        </div>
      </div>

      {/* 4 Headline KPI Cards */}
      <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 gap-4">
        <div className="rounded-md border border-[#222834] bg-[#101319] p-4">
          <div className="text-[11px] font-medium uppercase tracking-wider text-[#8C95A4]">
            Cost Saved (List Price)
          </div>
          <div className="mt-2 text-[32px] font-mono font-semibold text-[#34A87A] leading-none">
            -{BENCHMARK_SUMMARY.cost_saved_pct}%
          </div>
          <div className="mt-2 text-[12px] font-mono text-[#8C95A4]">
            ${BENCHMARK_SUMMARY.router_total_cost.toFixed(5)} vs ${BENCHMARK_SUMMARY.baseline_total_cost.toFixed(5)}
          </div>
        </div>

        <div className="rounded-md border border-[#222834] bg-[#101319] p-4">
          <div className="text-[11px] font-medium uppercase tracking-wider text-[#8C95A4]">
            p50 Median Latency
          </div>
          <div className="mt-2 text-[32px] font-mono font-semibold text-[#ECEEF2] leading-none">
            {BENCHMARK_SUMMARY.p50_change_pct}%
          </div>
          <div className="mt-2 text-[12px] font-mono text-[#8C95A4]">
            {BENCHMARK_SUMMARY.p50_router_ms} ms vs {BENCHMARK_SUMMARY.p50_baseline_ms} ms
          </div>
        </div>

        <div className="rounded-md border border-[#222834] bg-[#101319] p-4">
          <div className="text-[11px] font-medium uppercase tracking-wider text-[#8C95A4]">
            p95 Tail Latency
          </div>
          <div className="mt-2 text-[32px] font-mono font-semibold text-[#ECEEF2] leading-none">
            {BENCHMARK_SUMMARY.p95_change_pct}%
          </div>
          <div className="mt-2 text-[12px] font-mono text-[#8C95A4]">
            {BENCHMARK_SUMMARY.p95_router_ms} ms vs {BENCHMARK_SUMMARY.p95_baseline_ms} ms
          </div>
        </div>

        <div className="rounded-md border border-[#222834] bg-[#101319] p-4">
          <div className="text-[11px] font-medium uppercase tracking-wider text-[#8C95A4]">
            Accuracy Retained (n=50)
          </div>
          <div className="mt-2 text-[32px] font-mono font-semibold text-[#ECEEF2] leading-none">
            {BENCHMARK_SUMMARY.accuracy_retained_pct}%
          </div>
          <div className="mt-2 text-[12px] font-mono text-[#8C95A4]">
            {BENCHMARK_SUMMARY.router_correct}/50 vs {BENCHMARK_SUMMARY.baseline_correct}/50 ({BENCHMARK_SUMMARY.ci_95})
          </div>
        </div>
      </div>

      {/* 2x2 Charts Grid */}
      <div className="grid grid-cols-1 lg:grid-cols-2 gap-4">
        {/* 1. Pareto Scatter */}
        <div className="rounded-md border border-[#222834] bg-[#101319] p-4">
          <div className="flex items-center justify-between mb-3">
            <h3 className="text-[13px] font-semibold text-[#ECEEF2]">
              Pareto Frontier: Cost / 1k Queries vs Accuracy (%)
            </h3>
            <span className="text-[11px] font-mono text-[#5C6472]">Top-left is optimal</span>
          </div>
          <div className="h-60">
            <ResponsiveContainer width="100%" height="100%">
              <ScatterChart margin={{ top: 10, right: 20, bottom: 10, left: 0 }}>
                <CartesianGrid stroke="#1D2330" strokeDasharray="3 3" />
                <XAxis
                  type="number"
                  dataKey="cost_per_1k"
                  name="Cost/1k ($)"
                  stroke="#5C6472"
                  tick={{ fill: '#8C95A4', fontSize: 11 }}
                  domain={[0, 0.28]}
                />
                <YAxis
                  type="number"
                  dataKey="accuracy"
                  name="Accuracy (%)"
                  stroke="#5C6472"
                  tick={{ fill: '#8C95A4', fontSize: 11 }}
                  domain={[60, 100]}
                />
                <Tooltip
                  cursor={{ strokeDasharray: '3 3', stroke: '#2E3646' }}
                  contentStyle={{
                    backgroundColor: '#101319',
                    borderColor: '#2E3646',
                    fontSize: '12px',
                    color: '#ECEEF2',
                  }}
                />
                <Scatter name="Systems" data={PARETO_DATA}>
                  {PARETO_DATA.map((entry, idx) => (
                    <Cell key={idx} fill={entry.fill} />
                  ))}
                </Scatter>
              </ScatterChart>
            </ResponsiveContainer>
          </div>
          <div className="mt-2 flex flex-wrap gap-3 text-[11px] font-mono text-[#8C95A4]">
            {PARETO_DATA.map((d) => (
              <span key={d.name} className="flex items-center gap-1.5">
                <span className="w-2.5 h-2.5 rounded-full" style={{ backgroundColor: d.fill }} />
                {d.name}: ${d.cost_per_1k.toFixed(3)} · {d.accuracy}%
              </span>
            ))}
          </div>
        </div>

        {/* 2. Latency Distribution */}
        <div className="rounded-md border border-[#222834] bg-[#101319] p-4">
          <div className="flex items-center justify-between mb-3">
            <h3 className="text-[13px] font-semibold text-[#ECEEF2]">
              Latency Distribution (Router vs Always-Large)
            </h3>
            <span className="text-[11px] font-mono text-[#5C6472]">Query count</span>
          </div>
          <div className="h-60">
            <ResponsiveContainer width="100%" height="100%">
              <BarChart data={LATENCY_DIST_DATA}>
                <CartesianGrid stroke="#1D2330" strokeDasharray="3 3" />
                <XAxis dataKey="bucket" stroke="#5C6472" tick={{ fill: '#8C95A4', fontSize: 11 }} />
                <YAxis stroke="#5C6472" tick={{ fill: '#8C95A4', fontSize: 11 }} />
                <Tooltip
                  contentStyle={{
                    backgroundColor: '#101319',
                    borderColor: '#2E3646',
                    fontSize: '12px',
                    color: '#ECEEF2',
                  }}
                />
                <Legend wrapperStyle={{ fontSize: '11px' }} />
                <Bar dataKey="router" name="NeuroRoute" fill="#34A87A" radius={[2, 2, 0, 0]} />
                <Bar dataKey="baseline" name="Always-Large" fill="#4B5563" radius={[2, 2, 0, 0]} />
              </BarChart>
            </ResponsiveContainer>
          </div>
        </div>

        {/* 3. Query Mix & Cost by Path */}
        <div className="rounded-md border border-[#222834] bg-[#101319] p-4">
          <div className="flex items-center justify-between mb-3">
            <h3 className="text-[13px] font-semibold text-[#ECEEF2]">
              Query Volume by Execution Path
            </h3>
            <span className="text-[11px] font-mono text-[#5C6472]">n = 50 queries</span>
          </div>
          <div className="h-56">
            <ResponsiveContainer width="100%" height="100%">
              <BarChart data={PATH_MIX_DATA} layout="vertical" margin={{ left: 20 }}>
                <CartesianGrid stroke="#1D2330" strokeDasharray="3 3" />
                <XAxis type="number" stroke="#5C6472" tick={{ fill: '#8C95A4', fontSize: 11 }} />
                <YAxis
                  type="category"
                  dataKey="path"
                  stroke="#5C6472"
                  tick={{ fill: '#8C95A4', fontSize: 11 }}
                  width={110}
                />
                <Tooltip
                  contentStyle={{
                    backgroundColor: '#101319',
                    borderColor: '#2E3646',
                    fontSize: '12px',
                    color: '#ECEEF2',
                  }}
                />
                <Bar dataKey="queries" name="Queries" radius={[0, 2, 2, 0]}>
                  {PATH_MIX_DATA.map((entry, idx) => (
                    <Cell key={idx} fill={entry.fill} />
                  ))}
                </Bar>
              </BarChart>
            </ResponsiveContainer>
          </div>
        </div>

        {/* 4. Escalation Rate by Category */}
        <div className="rounded-md border border-[#222834] bg-[#101319] p-4">
          <div className="flex items-center justify-between mb-3">
            <h3 className="text-[13px] font-semibold text-[#ECEEF2]">
              Escalation Rate by Category (%)
            </h3>
            <span className="text-[11px] font-mono text-[#34A87A]">
              Precision: {BENCHMARK_SUMMARY.escalation_precision_pct}% fixed
            </span>
          </div>
          <div className="h-56">
            <ResponsiveContainer width="100%" height="100%">
              <BarChart data={ESCALATION_CATEGORY_DATA}>
                <CartesianGrid stroke="#1D2330" strokeDasharray="3 3" />
                <XAxis dataKey="category" stroke="#5C6472" tick={{ fill: '#8C95A4', fontSize: 11 }} />
                <YAxis stroke="#5C6472" tick={{ fill: '#8C95A4', fontSize: 11 }} />
                <Tooltip
                  contentStyle={{
                    backgroundColor: '#101319',
                    borderColor: '#2E3646',
                    fontSize: '12px',
                    color: '#ECEEF2',
                  }}
                />
                <Bar dataKey="rate" name="Escalation %" fill="#D94A4A" radius={[2, 2, 0, 0]} />
              </BarChart>
            </ResponsiveContainer>
          </div>
        </div>
      </div>

      {/* Ablation Strip */}
      <div className="rounded-md border border-[#222834] bg-[#101319] p-4">
        <div className="text-[12px] font-semibold uppercase tracking-wider text-[#8C95A4] mb-2.5">
          Ablation Study (Component Contribution)
        </div>
        <div className="grid grid-cols-1 sm:grid-cols-4 gap-3 text-[12px] font-mono">
          <div className="rounded border border-[#34A87A]/40 bg-[#34A87A]/10 p-2.5">
            <div className="text-[#34A87A] font-semibold">NeuroRoute (Full)</div>
            <div className="text-[#ECEEF2] mt-1">90.0% acc · $0.098/1k</div>
          </div>
          <div className="rounded border border-[#222834] bg-[#090B0F] p-2.5">
            <div className="text-[#8C95A4]">No Escalation Loop</div>
            <div className="text-[#ECEEF2] mt-1">82.0% acc · $0.072/1k</div>
          </div>
          <div className="rounded border border-[#222834] bg-[#090B0F] p-2.5">
            <div className="text-[#8C95A4]">No Independent Verifier</div>
            <div className="text-[#ECEEF2] mt-1">84.0% acc · $0.089/1k</div>
          </div>
          <div className="rounded border border-[#222834] bg-[#090B0F] p-2.5">
            <div className="text-[#8C95A4]">Always-Small (8B)</div>
            <div className="text-[#ECEEF2] mt-1">68.0% acc · $0.018/1k</div>
          </div>
        </div>
      </div>

      {/* Per-Query Table with Replay */}
      <div className="rounded-md border border-[#222834] bg-[#101319] overflow-hidden">
        <div className="px-4 py-3 border-b border-[#222834] flex items-center justify-between">
          <h3 className="text-[13px] font-semibold text-[#ECEEF2]">
            Per-Query Audit Log (Representative Sample of 50)
          </h3>
          <span className="text-[11px] font-mono text-[#5C6472]">
            Click Replay to animate stored trace in Live DAG
          </span>
        </div>
        <div className="overflow-x-auto">
          <table className="w-full text-left border-collapse text-[12px]">
            <thead>
              <tr className="border-b border-[#222834] bg-[#090B0F] text-[#8C95A4] font-mono text-[11px]">
                <th className="py-2.5 px-4">ID</th>
                <th className="py-2.5 px-4">Category</th>
                <th className="py-2.5 px-4">Query</th>
                <th className="py-2.5 px-4">Path</th>
                <th className="py-2.5 px-4">Escalated</th>
                <th className="py-2.5 px-4">Latency</th>
                <th className="py-2.5 px-4">Result</th>
                <th className="py-2.5 px-4 text-right">Action</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-[#222834]">
              {BENCHMARK_ROWS.map((row) => (
                <tr key={row.id} className="hover:bg-[#161B24]/60 transition-colors">
                  <td className="py-2.5 px-4 font-mono text-[#5C6472]">#{row.id}</td>
                  <td className="py-2.5 px-4 text-[#8C95A4]">{row.category}</td>
                  <td className="py-2.5 px-4 text-[#ECEEF2] max-w-md truncate">{row.query}</td>
                  <td className="py-2.5 px-4">
                    <span
                      style={{
                        color: PATH_COLOR_MAP[row.path],
                        borderColor: `${PATH_COLOR_MAP[row.path]}44`,
                      }}
                      className="font-mono text-[11px] px-1.5 py-0.5 rounded border"
                    >
                      {row.path}
                    </span>
                  </td>
                  <td className="py-2.5 px-4 font-mono">
                    {row.escalated ? (
                      <span className="text-[#D94A4A]">{row.escalation_label}</span>
                    ) : (
                      <span className="text-[#5C6472]">No</span>
                    )}
                  </td>
                  <td className="py-2.5 px-4 font-mono text-[#8C95A4]">{row.router_ms} ms</td>
                  <td className="py-2.5 px-4">
                    {row.router_correct ? (
                      <span className="inline-flex items-center gap-1 text-[#34A87A] font-mono">
                        <Check className="w-3.5 h-3.5" /> Pass
                      </span>
                    ) : (
                      <span className="inline-flex items-center gap-1 text-[#D94A4A] font-mono">
                        <XIcon className="w-3.5 h-3.5" /> Miss
                      </span>
                    )}
                  </td>
                  <td className="py-2.5 px-4 text-right">
                    <button
                      onClick={() => onReplayQuery(row.replay_example_id)}
                      className="inline-flex items-center gap-1 px-2.5 py-1 rounded border border-[#222834] bg-[#090B0F] hover:border-[#4B83E8] text-[#ECEEF2] font-mono text-[11px] transition-colors cursor-pointer"
                    >
                      <RotateCcw className="w-3 h-3" />
                      <span>Replay</span>
                    </button>
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </div>
    </div>
  );
};
