import React, { useEffect, useState } from 'react';
import { RefreshCw, RotateCcw, Check, X as XIcon } from 'lucide-react';
import { getBenchmarkResults } from '../api/client';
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
import { PathId } from '../types';

interface BenchmarkScreenProps {
  onReplayQuery: (queryText: string) => void;
  apiConnected?: boolean;
}

const PATH_COLOR_MAP: Record<PathId, string> = {
  A: '#34A87A',
  B: '#4B83E8',
  C: '#D99126',
  CACHE: '#3D9CA8',
};

export const BenchmarkScreen: React.FC<BenchmarkScreenProps> = ({
  onReplayQuery,
  apiConnected = false,
}) => {
  const [isRunning, setIsRunning] = useState(false);
  const [liveSummary, setLiveSummary] = useState<Record<string, unknown> | null>(null);
  const [errorMsg, setErrorMsg] = useState<string | null>(null);

  const fetchResults = () => {
    if (!apiConnected) return;
    setIsRunning(true);
    setErrorMsg(null);
    getBenchmarkResults()
      .then((res) => {
        if (res) setLiveSummary(res);
      })
      .catch((err) => {
        setErrorMsg(err instanceof Error ? err.message : 'Failed to load benchmark results');
      })
      .finally(() => setIsRunning(false));
  };

  useEffect(() => {
    if (!apiConnected) {
      setLiveSummary(null);
      return;
    }
    fetchResults();
  }, [apiConnected]);

  const liveSystems = (liveSummary?.systems ?? null) as Record<string, Record<string, number>> | null;
  const isLive = liveSummary?.status === 'live' && liveSystems !== null;
  const isMockRefused = liveSummary?.status === 'mock';

  const liveRowsRaw = Array.isArray(liveSummary?.rows)
    ? (liveSummary.rows as Record<string, string>[])
    : [];

  if (!apiConnected || !isLive) {
    return (
      <div className="space-y-4">
        <div className="rounded-md border border-[#222834] bg-[#101319] p-5 flex items-center justify-between gap-4">
          <div>
            <h1 className="text-[16px] font-semibold text-[#ECEEF2]">
              50-Query Benchmark (Live Measured Results)
            </h1>
            <p className="text-[12px] text-[#8C95A4] font-mono mt-1">
              {isMockRefused
                ? 'Refusing to render mock benchmark (`status: "mock"`). Run `python backend/bench/run_benchmark.py` with live keys.'
                : errorMsg
                  ? `Error: ${errorMsg}`
                  : 'Connect Local API (top-right) with your nr_local_... token to load measured results/summary.json and results/benchmark_latest.csv.'}
            </p>
          </div>
          {apiConnected && (
            <button
              onClick={fetchResults}
              disabled={isRunning}
              className="flex items-center gap-1.5 rounded bg-[#ECEEF2] hover:bg-white disabled:opacity-50 text-[#090B0F] text-[13px] font-semibold px-3.5 py-2 cursor-pointer"
            >
              <RefreshCw className={`w-3.5 h-3.5 ${isRunning ? 'animate-spin' : ''}`} />
              <span>Refresh</span>
            </button>
          )}
        </div>
      </div>
    );
  }

  const nrSys = liveSystems.neuroroute;
  const lgSys = liveSystems.always_large_with_pipeline ?? liveSystems.always_large;

  const nrCost = nrSys?.total_cost_usd ?? 0;
  const lgCost = lgSys?.total_cost_usd ?? 0;
  const costSavedPct = lgCost > 0 ? Number((((lgCost - nrCost) / lgCost) * 100).toFixed(1)) : 0;

  const p50Router = Math.round(nrSys?.p50_latency_ms ?? 0);
  const p50Base = Math.round(lgSys?.p50_latency_ms ?? 0);
  const p50DeltaPct = p50Base > 0 ? Number((((p50Router - p50Base) / p50Base) * 100).toFixed(1)) : 0;

  const p95Router = Math.round(nrSys?.p95_latency_ms ?? 0);
  const p95Base = Math.round(lgSys?.p95_latency_ms ?? 0);
  const p95DeltaPct = p95Base > 0 ? Number((((p95Router - p95Base) / p95Base) * 100).toFixed(1)) : 0;

  const totalQ = nrSys?.queries ?? 50;
  const nrAccPct = Number(((nrSys?.accuracy ?? 0) * 100).toFixed(1));
  const lgAccPct = Number(((lgSys?.accuracy ?? 0) * 100).toFixed(1));
  const nrCorrectCount = Math.round((nrSys?.accuracy ?? 0) * totalQ);
  const lgCorrectCount = Math.round((lgSys?.accuracy ?? 0) * totalQ);

  const perCategory = (liveSummary?.per_category ?? null) as Record<string, Record<string, Record<string, number>>> | null;
  const proj70 = (liveSummary?.projected_70pct_easy ?? null) as Record<string, unknown> | null;

  const paretoPoints = [
    { key: 'always_small', name: 'Always-Small', fill: '#8c95a4' },
    { key: 'always_large', name: 'Always-Large (Raw)', fill: '#D99126' },
    { key: 'always_large_with_pipeline', name: 'Large + Pipeline', fill: '#D94A4A' },
    { key: 'no_escalation', name: 'No Escalation', fill: '#4B83E8' },
    { key: 'no_verifier', name: 'No Verifier', fill: '#3D9CA8' },
    { key: 'neuroroute', name: 'NeuroRoute (Full)', fill: '#34A87A' },
  ]
    .filter((item) => liveSystems[item.key])
    .map((item) => {
      const s = liveSystems[item.key];
      const per1k = s.queries > 0 ? (s.total_cost_usd / s.queries) * 1000 : 0;
      return {
        name: item.name,
        cost_per_1k: Number(per1k.toFixed(4)),
        accuracy: Number((s.accuracy * 100).toFixed(1)),
        fill: item.fill,
      };
    });

  const allCsvRows = Array.isArray(liveSummary?.all_rows)
    ? (liveSummary.all_rows as Record<string, string>[])
    : liveRowsRaw;
  const lgRows = allCsvRows.filter((r) => r.system === 'always_large_with_pipeline');

  const latencyBuckets = [
    { bucket: '<500ms', min: 0, max: 500 },
    { bucket: '500-1.5s', min: 500, max: 1500 },
    { bucket: '1.5-3.0s', min: 1500, max: 3000 },
    { bucket: '3.0-5.0s', min: 3000, max: 5000 },
    { bucket: '>5.0s', min: 5000, max: 999999 },
  ].map((b) => ({
    bucket: b.bucket,
    router: liveRowsRaw.filter((r) => Number(r.latency_ms) >= b.min && Number(r.latency_ms) < b.max).length,
    baseline: lgRows.filter((r) => Number(r.latency_ms) >= b.min && Number(r.latency_ms) < b.max).length,
  }));

  const pathMix = [
    { path: 'Blocked', count: liveRowsRaw.filter((r) => r.path_taken === 'BLOCKED').length, fill: '#D94A4A' },
    { path: 'Cache', count: liveRowsRaw.filter((r) => r.path_taken === 'CACHE').length, fill: '#3D9CA8' },
    { path: 'Path A', count: liveRowsRaw.filter((r) => r.path_taken === 'A').length, fill: '#34A87A' },
    { path: 'Path B', count: liveRowsRaw.filter((r) => r.path_taken === 'B').length, fill: '#4B83E8' },
    { path: 'Path C', count: liveRowsRaw.filter((r) => r.path_taken === 'C').length, fill: '#D99126' },
  ].filter((p) => p.count > 0);

  const cats = ['trivial', 'retrieval', 'math_tools', 'multi_step', 'adversarial'];
  const escByCat = cats.map((cat) => {
    const grp = liveRowsRaw.filter((r) => r.category === cat);
    const esc = grp.filter((r) => Number(r.escalations ?? 0) > 0).length;
    return {
      category: `${cat} (${grp.length})`,
      rate: grp.length > 0 ? Number(((esc / grp.length) * 100).toFixed(1)) : 0,
    };
  });

  return (
    <div className="space-y-5">
      <div className="rounded-md border border-[#222834] bg-[#101319] p-4 flex flex-col md:flex-row md:items-center justify-between gap-4">
        <div className="space-y-1">
          <div className="flex items-center gap-2.5">
            <h1 className="text-[16px] font-semibold text-[#ECEEF2]">
              50-Query Benchmark: Live Measured Results
            </h1>
            <span className="text-[11px] font-mono px-2 py-0.5 rounded border border-[#34A87A]/40 bg-[#34A87A]/10 text-[#34A87A]">
              status: live · n={totalQ}
            </span>
          </div>
          <p className="text-[12px] text-[#8C95A4] font-mono">
            Source: results/summary.json &amp; results/benchmark_latest.csv
          </p>
        </div>

        <button
          onClick={fetchResults}
          disabled={isRunning}
          className="flex items-center gap-1.5 rounded bg-[#ECEEF2] hover:bg-white disabled:opacity-50 text-[#090B0F] text-[13px] font-semibold px-3.5 py-2 transition-colors cursor-pointer self-start md:self-auto"
        >
          <RefreshCw className={`w-3.5 h-3.5 ${isRunning ? 'animate-spin' : ''}`} />
          <span>{isRunning ? 'Refreshing...' : 'Refresh Results'}</span>
        </button>
      </div>

      <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 gap-4">
        <div className="rounded-md border border-[#222834] bg-[#101319] p-4">
          <div className="text-[11px] font-medium uppercase tracking-wider text-[#8C95A4]">
            Cost Delta vs Large Pipeline
          </div>
          <div className={`mt-2 text-[32px] font-mono font-semibold leading-none ${costSavedPct >= 0 ? 'text-[#34A87A]' : 'text-[#D99126]'}`}>
            {costSavedPct >= 0 ? `-${costSavedPct}%` : `+${Math.abs(costSavedPct)}%`}
          </div>
          <div className="mt-2 text-[12px] font-mono text-[#8C95A4]">
            ${nrCost.toFixed(5)} vs ${lgCost.toFixed(5)}
          </div>
        </div>

        <div className="rounded-md border border-[#222834] bg-[#101319] p-4">
          <div className="text-[11px] font-medium uppercase tracking-wider text-[#8C95A4]">
            p50 Median Latency
          </div>
          <div className={`mt-2 text-[32px] font-mono font-semibold leading-none ${p50DeltaPct <= 0 ? 'text-[#34A87A]' : 'text-[#D99126]'}`}>
            {p50DeltaPct > 0 ? `+${p50DeltaPct}%` : `${p50DeltaPct}%`}
          </div>
          <div className="mt-2 text-[12px] font-mono text-[#8C95A4]">
            {p50Router} ms vs {p50Base} ms
          </div>
        </div>

        <div className="rounded-md border border-[#222834] bg-[#101319] p-4">
          <div className="text-[11px] font-medium uppercase tracking-wider text-[#8C95A4]">
            p95 Tail Latency
          </div>
          <div className={`mt-2 text-[32px] font-mono font-semibold leading-none ${p95DeltaPct <= 0 ? 'text-[#34A87A]' : 'text-[#D99126]'}`}>
            {p95DeltaPct > 0 ? `+${p95DeltaPct}%` : `${p95DeltaPct}%`}
          </div>
          <div className="mt-2 text-[12px] font-mono text-[#8C95A4]">
            {p95Router} ms vs {p95Base} ms
          </div>
        </div>

        <div className="rounded-md border border-[#222834] bg-[#101319] p-4">
          <div className="text-[11px] font-medium uppercase tracking-wider text-[#8C95A4]">
            Accuracy (n={totalQ})
          </div>
          <div className="mt-2 text-[32px] font-mono font-semibold text-[#34A87A] leading-none">
            {nrAccPct}% <span className="text-[16px] text-[#8C95A4]">vs {lgAccPct}%</span>
          </div>
          <div className="mt-2 text-[12px] font-mono text-[#8C95A4]">
            {nrCorrectCount}/{totalQ} vs {lgCorrectCount}/{totalQ}
          </div>
        </div>
      </div>

      <div className="grid grid-cols-1 lg:grid-cols-2 gap-4">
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
                <XAxis type="number" dataKey="cost_per_1k" name="Cost/1k ($)" stroke="#5C6472" tick={{ fill: '#8C95A4', fontSize: 11 }} domain={[0, 'auto']} />
                <YAxis type="number" dataKey="accuracy" name="Accuracy (%)" stroke="#5C6472" tick={{ fill: '#8C95A4', fontSize: 11 }} domain={[40, 100]} />
                <Tooltip contentStyle={{ backgroundColor: '#101319', borderColor: '#2E3646', fontSize: '12px', color: '#ECEEF2' }} itemStyle={{ color: '#ECEEF2' }} labelStyle={{ color: '#8C95A4' }} />
                <Scatter name="Systems" data={paretoPoints}>
                  {paretoPoints.map((entry, idx) => (
                    <Cell key={idx} fill={entry.fill} />
                  ))}
                </Scatter>
              </ScatterChart>
            </ResponsiveContainer>
          </div>
          <div className="mt-2 flex flex-wrap gap-3 text-[11px] font-mono text-[#8C95A4]">
            {paretoPoints.map((d) => (
              <span key={d.name} className="flex items-center gap-1.5">
                <span className="w-2.5 h-2.5 rounded-full" style={{ backgroundColor: d.fill }} />
                {d.name}: ${d.cost_per_1k.toFixed(3)} · {d.accuracy}%
              </span>
            ))}
          </div>
        </div>

        <div className="rounded-md border border-[#222834] bg-[#101319] p-4">
          <div className="flex items-center justify-between mb-3">
            <h3 className="text-[13px] font-semibold text-[#ECEEF2]">
              Latency Distribution (NeuroRoute vs Large Pipeline)
            </h3>
            <span className="text-[11px] font-mono text-[#5C6472]">Query count</span>
          </div>
          <div className="h-60">
            <ResponsiveContainer width="100%" height="100%">
              <BarChart data={latencyBuckets}>
                <CartesianGrid stroke="#1D2330" strokeDasharray="3 3" />
                <XAxis dataKey="bucket" stroke="#5C6472" tick={{ fill: '#8C95A4', fontSize: 11 }} />
                <YAxis stroke="#5C6472" tick={{ fill: '#8C95A4', fontSize: 11 }} />
                <Tooltip contentStyle={{ backgroundColor: '#101319', borderColor: '#2E3646', fontSize: '12px', color: '#ECEEF2' }} itemStyle={{ color: '#ECEEF2' }} labelStyle={{ color: '#8C95A4' }} />
                <Legend wrapperStyle={{ fontSize: '11px' }} />
                <Bar dataKey="router" name="NeuroRoute" fill="#34A87A" radius={[2, 2, 0, 0]} />
                <Bar dataKey="baseline" name="Large Pipeline" fill="#4B5563" radius={[2, 2, 0, 0]} />
              </BarChart>
            </ResponsiveContainer>
          </div>
        </div>

        <div className="rounded-md border border-[#222834] bg-[#101319] p-4">
          <div className="flex items-center justify-between mb-3">
            <h3 className="text-[13px] font-semibold text-[#ECEEF2]">
              Query Volume by Execution Path
            </h3>
            <span className="text-[11px] font-mono text-[#5C6472]">n = {liveRowsRaw.length}</span>
          </div>
          <div className="h-56">
            <ResponsiveContainer width="100%" height="100%">
              <BarChart data={pathMix} layout="vertical" margin={{ left: 20 }}>
                <CartesianGrid stroke="#1D2330" strokeDasharray="3 3" />
                <XAxis type="number" stroke="#5C6472" tick={{ fill: '#8C95A4', fontSize: 11 }} />
                <YAxis type="category" dataKey="path" stroke="#5C6472" tick={{ fill: '#8C95A4', fontSize: 11 }} width={80} />
                <Tooltip contentStyle={{ backgroundColor: '#101319', borderColor: '#2E3646', fontSize: '12px', color: '#ECEEF2' }} itemStyle={{ color: '#ECEEF2' }} labelStyle={{ color: '#8C95A4' }} />
                <Bar dataKey="count" name="Queries" radius={[0, 2, 2, 0]}>
                  {pathMix.map((entry, idx) => (
                    <Cell key={idx} fill={entry.fill} />
                  ))}
                </Bar>
              </BarChart>
            </ResponsiveContainer>
          </div>
        </div>

        <div className="rounded-md border border-[#222834] bg-[#101319] p-4">
          <div className="flex items-center justify-between mb-3">
            <h3 className="text-[13px] font-semibold text-[#ECEEF2]">
              Escalation Rate by Category (%)
            </h3>
            <span className="text-[11px] font-mono text-[#8C95A4]">
              {nrSys?.escalations ?? 0} escalations · ${(nrSys?.wasted_cost_usd ?? 0).toFixed(5)} wasted
            </span>
          </div>
          <div className="h-56">
            <ResponsiveContainer width="100%" height="100%">
              <BarChart data={escByCat}>
                <CartesianGrid stroke="#1D2330" strokeDasharray="3 3" />
                <XAxis dataKey="category" stroke="#5C6472" tick={{ fill: '#8C95A4', fontSize: 11 }} />
                <YAxis stroke="#5C6472" tick={{ fill: '#8C95A4', fontSize: 11 }} />
                <Tooltip contentStyle={{ backgroundColor: '#101319', borderColor: '#2E3646', fontSize: '12px', color: '#ECEEF2' }} itemStyle={{ color: '#ECEEF2' }} labelStyle={{ color: '#8C95A4' }} />
                <Bar dataKey="rate" name="Escalation %" fill="#D94A4A" radius={[2, 2, 0, 0]} />
              </BarChart>
            </ResponsiveContainer>
          </div>
        </div>
      </div>

      <div className="rounded-md border border-[#222834] bg-[#101319] p-4">
        <div className="text-[12px] font-semibold uppercase tracking-wider text-[#8C95A4] mb-2.5">
          Ablation Study (Live Measured)
        </div>
        <div className="grid grid-cols-1 sm:grid-cols-5 gap-3 text-[12px] font-mono">
          {([
            ['neuroroute', 'NeuroRoute (Full)', true],
            ['no_escalation', 'No Escalation', false],
            ['no_verifier', 'No Verifier', false],
            ['always_large_with_pipeline', 'Large + Pipeline', false],
            ['always_small', 'Always-Small', false],
          ] as const).map(([key, label, highlight]) => {
            const s = liveSystems[key];
            if (!s) return null;
            return (
              <div
                key={key}
                className={`rounded border p-2.5 ${
                  highlight ? 'border-[#34A87A]/40 bg-[#34A87A]/10' : 'border-[#222834] bg-[#090B0F]'
                }`}
              >
                <div className={highlight ? 'text-[#34A87A] font-semibold' : 'text-[#8C95A4]'}>{label}</div>
                <div className="text-[#ECEEF2] mt-1">
                  {(s.accuracy * 100).toFixed(0)}% acc · ${s.total_cost_usd.toFixed(5)}
                </div>
              </div>
            );
          })}
        </div>
      </div>

      {perCategory && (
        <div className="rounded-md border border-[#222834] bg-[#101319] overflow-hidden">
          <div className="px-4 py-3 border-b border-[#222834] flex flex-col sm:flex-row sm:items-center justify-between gap-2">
            <h3 className="text-[13px] font-semibold text-[#ECEEF2]">
              Per-Category Breakdown (Measured Accuracy &amp; Cost)
            </h3>
            {proj70 && (
              <span className="text-[11px] font-mono text-[#D99126]">
                {String(proj70.label ?? 'Projection')}: {String(proj70.projected_cost_saved_pct ?? 0)}%
              </span>
            )}
          </div>
          <div className="overflow-x-auto">
            <table className="w-full text-left border-collapse text-[12px] font-mono">
              <thead>
                <tr className="border-b border-[#222834] bg-[#090B0F] text-[#8C95A4] text-[11px]">
                  <th className="py-2 px-4">Category</th>
                  <th className="py-2 px-4">NeuroRoute Acc</th>
                  <th className="py-2 px-4">NeuroRoute Cost</th>
                  <th className="py-2 px-4">Large-Pipeline Acc</th>
                  <th className="py-2 px-4">Large-Pipeline Cost</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-[#222834]">
                {Object.entries(perCategory).map(([cat, sysMap]) => {
                  const nrC = sysMap.neuroroute;
                  const lgC = sysMap.always_large_with_pipeline ?? sysMap.always_large;
                  return (
                    <tr key={cat}>
                      <td className="py-2 px-4 text-[#ECEEF2]">{cat}</td>
                      <td className="py-2 px-4 text-[#34A87A]">{nrC ? `${(nrC.accuracy * 100).toFixed(0)}%` : '—'}</td>
                      <td className="py-2 px-4 text-[#ECEEF2]">{nrC ? `$${nrC.total_cost_usd.toFixed(5)}` : '—'}</td>
                      <td className="py-2 px-4 text-[#8C95A4]">{lgC ? `${(lgC.accuracy * 100).toFixed(0)}%` : '—'}</td>
                      <td className="py-2 px-4 text-[#8C95A4]">{lgC ? `$${lgC.total_cost_usd.toFixed(5)}` : '—'}</td>
                    </tr>
                  );
                })}
              </tbody>
            </table>
          </div>
        </div>
      )}

      <div className="rounded-md border border-[#222834] bg-[#101319] overflow-hidden">
        <div className="px-4 py-3 border-b border-[#222834] flex items-center justify-between">
          <h3 className="text-[13px] font-semibold text-[#ECEEF2]">
            Per-Query Audit Log ({liveRowsRaw.length} Measured Queries)
          </h3>
          <span className="text-[11px] font-mono text-[#5C6472]">
            Click Run Live to execute in Router
          </span>
        </div>
        <div className="overflow-x-auto max-h-[420px] overflow-y-auto">
          <table className="w-full text-left border-collapse text-[12px]">
            <thead className="sticky top-0 bg-[#090B0F]">
              <tr className="border-b border-[#222834] text-[#8C95A4] font-mono text-[11px]">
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
              {liveRowsRaw.map((r, idx) => {
                const rawPath = String(r.path_taken ?? 'A').toUpperCase();
                const path: PathId = rawPath === 'CACHE' ? 'CACHE' : rawPath.includes('B') ? 'B' : rawPath.includes('C') ? 'C' : 'A';
                const esc = Number(r.escalations ?? 0) > 0;
                const pass = r.correct === '1' || r.correct === 'true';
                return (
                  <tr key={r.id || idx} className="hover:bg-[#161B24]/60 transition-colors">
                    <td className="py-2 px-4 font-mono text-[#5C6472]">#{r.id}</td>
                    <td className="py-2 px-4 text-[#8C95A4]">{r.category}</td>
                    <td className="py-2 px-4 text-[#ECEEF2] max-w-md truncate">{r.query}</td>
                    <td className="py-2 px-4">
                      <span
                        style={{
                          color: rawPath === 'BLOCKED' ? '#D94A4A' : PATH_COLOR_MAP[path],
                          borderColor: rawPath === 'BLOCKED' ? '#D94A4A44' : `${PATH_COLOR_MAP[path]}44`,
                        }}
                        className="font-mono text-[11px] px-1.5 py-0.5 rounded border"
                      >
                        {rawPath}
                      </span>
                    </td>
                    <td className="py-2 px-4 font-mono">
                      {esc ? <span className="text-[#D94A4A]">{r.escalations} esc</span> : <span className="text-[#5C6472]">No</span>}
                    </td>
                    <td className="py-2 px-4 font-mono text-[#8C95A4]">{Math.round(Number(r.latency_ms ?? 0))} ms</td>
                    <td className="py-2 px-4">
                      {pass ? (
                        <span className="inline-flex items-center gap-1 text-[#34A87A] font-mono"><Check className="w-3.5 h-3.5" /> Pass</span>
                      ) : (
                        <span className="inline-flex items-center gap-1 text-[#D94A4A] font-mono"><XIcon className="w-3.5 h-3.5" /> Miss</span>
                      )}
                    </td>
                    <td className="py-2 px-4 text-right">
                      <button
                        onClick={() => onReplayQuery(r.query)}
                        className="inline-flex items-center gap-1 px-2.5 py-1 rounded border border-[#222834] bg-[#090B0F] hover:border-[#4B83E8] text-[#ECEEF2] font-mono text-[11px] transition-colors cursor-pointer"
                      >
                        <RotateCcw className="w-3 h-3" />
                        <span>Run Live</span>
                      </button>
                    </td>
                  </tr>
                );
              })}
            </tbody>
          </table>
        </div>
      </div>
    </div>
  );
};
