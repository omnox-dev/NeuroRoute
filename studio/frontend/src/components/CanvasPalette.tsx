import React, { useState } from 'react';
import {
  Cpu,
  Database,
  FolderSearch,
  Gauge,
  Plus,
  Save,
  Search,
  ShieldAlert,
  ShieldCheck,
  Terminal,
  Zap,
} from 'lucide-react';

export type NodeType =
  | 'cache'
  | 'guardrail'
  | 'tier0_classifier'
  | 'llm'
  | 'retrieve'
  | 'tool'
  | 'confidence_gate'
  | 'verifier';

export interface PaletteNodeSpec {
  type: NodeType;
  label: string;
  subtitle: string;
  accent: string;
  icon: React.ReactNode;
  defaultConfig: Record<string, unknown>;
}

export const PALETTE_NODES: PaletteNodeSpec[] = [
  {
    type: 'cache',
    label: 'Cache',
    subtitle: 'Exact / normalized hash',
    accent: '#3D9CA8',
    icon: <Database className="w-3.5 h-3.5" />,
    defaultConfig: { mode: 'exact_normalized' },
  },
  {
    type: 'guardrail',
    label: 'Guardrail',
    subtitle: 'Injection & PII filter',
    accent: '#D94A4A',
    icon: <ShieldAlert className="w-3.5 h-3.5" />,
    defaultConfig: { block_injection: true, flag_pii: true },
  },
  {
    type: 'tier0_classifier',
    label: 'Tier 0 Classifier',
    subtitle: 'Pure NumPy (<1 ms)',
    accent: '#34A87A',
    icon: <Zap className="w-3.5 h-3.5" />,
    defaultConfig: {
      reasoning_depth_b: 0.4,
      needs_retrieval_b: 0.5,
      needs_tool_c: 0.5,
      domain_risk_c: 0.6,
    },
  },
  {
    type: 'llm',
    label: 'LLM Node',
    subtitle: 'Groq / Gemini caller',
    accent: '#34A87A',
    icon: <Cpu className="w-3.5 h-3.5" />,
    defaultConfig: {
      provider: 'groq',
      model: 'llama-3.1-8b-instant',
      samples: 1,
      temp: 0.2,
    },
  },
  {
    type: 'retrieve',
    label: 'Retrieve (BM25)',
    subtitle: 'Local corpus search',
    accent: '#4B83E8',
    icon: <Search className="w-3.5 h-3.5" />,
    defaultConfig: { top_k: 3 },
  },
  {
    type: 'tool',
    label: 'Tool Sandbox',
    subtitle: 'Restricted Python AST',
    accent: '#D99126',
    icon: <Terminal className="w-3.5 h-3.5" />,
    defaultConfig: { sandbox: 'restricted_ast' },
  },
  {
    type: 'confidence_gate',
    label: 'Confidence Gate',
    subtitle: 'Escalate if below threshold',
    accent: '#D99126',
    icon: <Gauge className="w-3.5 h-3.5" />,
    defaultConfig: { threshold: 0.75 },
  },
  {
    type: 'verifier',
    label: 'Verifier',
    subtitle: 'Independent Gemini check',
    accent: '#D99126',
    icon: <ShieldCheck className="w-3.5 h-3.5" />,
    defaultConfig: { provider: 'gemini', model: 'gemini-2.0-flash' },
  },
];

export interface CanvasPaletteProps {
  onAddNode: (type: NodeType, defaultConfig: Record<string, unknown>) => void;
  onScanRepo: (path: string) => void | Promise<void>;
  onAddUnlinkedRoute: (method: string, path: string) => void;
  onSaveGraph: () => void | Promise<void>;
  scanning?: boolean;
  saving?: boolean;
  defaultRepoPath?: string;
}

export const CanvasPalette: React.FC<CanvasPaletteProps> = ({
  onAddNode,
  onScanRepo,
  onAddUnlinkedRoute,
  onSaveGraph,
  scanning = false,
  saving = false,
  defaultRepoPath = '.',
}) => {
  const [repoPath, setRepoPath] = useState(defaultRepoPath);
  const [routeMethod, setRouteMethod] = useState('POST');
  const [routePath, setRoutePath] = useState('/v1/chat');

  const handleScanSubmit = (e: React.FormEvent) => {
    e.preventDefault();
    const trimmed = repoPath.trim() || '.';
    void onScanRepo(trimmed);
  };

  const handleRouteSubmit = (e: React.FormEvent) => {
    e.preventDefault();
    const trimmed = routePath.trim();
    if (!trimmed) return;
    onAddUnlinkedRoute(routeMethod, trimmed.startsWith('/') ? trimmed : `/${trimmed}`);
    setRoutePath('');
  };

  return (
    <aside className="w-full lg:w-[272px] shrink-0 rounded-md border border-[#222834] bg-[#101319] p-3 flex flex-col gap-3.5">
      {/* Save Graph */}
      <div className="flex items-center justify-between gap-2 pb-2.5 border-b border-[#222834]">
        <div>
          <h3 className="text-[12px] font-semibold text-[#ECEEF2] tracking-tight">
            Pipeline Authoring
          </h3>
          <p className="text-[11px] text-[#5C6472]">Click a node to add to canvas</p>
        </div>
        <button
          type="button"
          onClick={() => void onSaveGraph()}
          disabled={saving}
          className="inline-flex items-center gap-1.5 px-2.5 py-1.5 rounded border border-[#2E3646] bg-[#161B24] hover:border-[#34A87A]/60 text-[11px] font-medium text-[#ECEEF2] disabled:opacity-50 cursor-pointer transition-colors"
        >
          <Save className="w-3 h-3 text-[#34A87A]" />
          <span>{saving ? 'Saving...' : 'Save Graph'}</span>
        </button>
      </div>

      {/* Node Palette */}
      <div className="grid grid-cols-2 lg:grid-cols-1 gap-1.5">
        {PALETTE_NODES.map((spec) => (
          <button
            key={spec.type}
            type="button"
            onClick={() => onAddNode(spec.type, { ...spec.defaultConfig })}
            className="group w-full text-left rounded border border-[#222834] bg-[#090B0F] hover:bg-[#161B24] hover:border-[#2E3646] px-2.5 py-2 flex items-center justify-between gap-2 transition-colors cursor-pointer"
          >
            <div className="flex items-center gap-2 min-w-0">
              <span
                style={{ color: spec.accent }}
                className="shrink-0 flex items-center justify-center"
              >
                {spec.icon}
              </span>
              <div className="min-w-0">
                <div className="text-[12px] font-medium text-[#ECEEF2] truncate">
                  {spec.label}
                </div>
                <div className="text-[10px] text-[#5C6472] truncate">{spec.subtitle}</div>
              </div>
            </div>
            <Plus className="w-3.5 h-3.5 text-[#5C6472] group-hover:text-[#ECEEF2] shrink-0" />
          </button>
        ))}
      </div>

      {/* Scan Local Repo */}
      <form
        onSubmit={handleScanSubmit}
        className="pt-2.5 border-t border-[#222834] flex flex-col gap-1.5"
      >
        <label className="text-[11px] font-medium text-[#8C95A4] flex items-center gap-1.5">
          <FolderSearch className="w-3.5 h-3.5 text-[#4B83E8]" />
          <span>Scan Local Repo (Offline AST)</span>
        </label>
        <div className="flex items-center gap-1.5">
          <input
            type="text"
            value={repoPath}
            onChange={(e) => setRepoPath(e.target.value)}
            placeholder="C:\path\to\repo"
            className="flex-1 min-w-0 rounded border border-[#222834] bg-[#090B0F] px-2 py-1.5 text-[11px] font-mono text-[#ECEEF2] placeholder-[#5C6472] focus:outline-none focus:border-[#2E3646]"
          />
          <button
            type="submit"
            disabled={scanning}
            className="px-2.5 py-1.5 rounded border border-[#2E3646] bg-[#161B24] hover:border-[#4B83E8]/60 text-[11px] font-medium text-[#ECEEF2] disabled:opacity-50 cursor-pointer shrink-0 transition-colors"
          >
            {scanning ? 'Scanning...' : 'Scan'}
          </button>
        </div>
      </form>

      {/* Add Unlinked Route */}
      <form
        onSubmit={handleRouteSubmit}
        className="pt-2.5 border-t border-[#222834] flex flex-col gap-1.5"
      >
        <label className="text-[11px] font-medium text-[#8C95A4]">
          Add Unlinked Route
        </label>
        <div className="flex items-center gap-1.5">
          <select
            value={routeMethod}
            onChange={(e) => setRouteMethod(e.target.value)}
            className="rounded border border-[#222834] bg-[#090B0F] px-1.5 py-1.5 text-[11px] font-mono text-[#ECEEF2] focus:outline-none focus:border-[#2E3646]"
          >
            <option value="POST">POST</option>
            <option value="GET">GET</option>
            <option value="PUT">PUT</option>
            <option value="DELETE">DEL</option>
          </select>
          <input
            type="text"
            value={routePath}
            onChange={(e) => setRoutePath(e.target.value)}
            placeholder="/v1/endpoint"
            className="flex-1 min-w-0 rounded border border-[#222834] bg-[#090B0F] px-2 py-1.5 text-[11px] font-mono text-[#ECEEF2] placeholder-[#5C6472] focus:outline-none focus:border-[#2E3646]"
          />
          <button
            type="submit"
            className="px-2 py-1.5 rounded border border-[#2E3646] bg-[#161B24] hover:border-[#34A87A]/60 text-[11px] font-medium text-[#ECEEF2] cursor-pointer shrink-0 transition-colors"
          >
            Add
          </button>
        </div>
      </form>
    </aside>
  );
};
