import React from 'react';
import { Sliders, Trash2, X } from 'lucide-react';

export interface InspectableNode {
  id: string;
  type: string;
  label?: string;
  config: Record<string, unknown>;
}

export interface NodeInspectorProps {
  node: InspectableNode | null;
  onUpdateConfig: (nodeId: string, nextConfig: Record<string, unknown>) => void;
  onDeleteNode: (nodeId: string) => void;
  onClose?: () => void;
}

const SLIDER_FIELDS: Record<string, { label: string; min: number; max: number; step: number }> = {
  threshold: { label: 'Confidence Threshold', min: 0.1, max: 0.99, step: 0.01 },
  temp: { label: 'Temperature', min: 0.0, max: 1.5, step: 0.05 },
  reasoning_depth_b: { label: 'Reasoning Depth -> Path B', min: 0.05, max: 0.95, step: 0.05 },
  needs_retrieval_b: { label: 'Needs Retrieval -> Path B', min: 0.05, max: 0.95, step: 0.05 },
  needs_tool_c: { label: 'Needs Tool -> Path C', min: 0.05, max: 0.95, step: 0.05 },
  domain_risk_c: { label: 'Domain Risk -> Path C', min: 0.05, max: 0.95, step: 0.05 },
};

export const NodeInspector: React.FC<NodeInspectorProps> = ({
  node,
  onUpdateConfig,
  onDeleteNode,
  onClose,
}) => {
  if (!node) {
    return (
      <aside className="w-full lg:w-[272px] shrink-0 rounded-md border border-[#222834] bg-[#101319] p-4 flex flex-col items-center justify-center text-center min-h-[200px]">
        <Sliders className="w-5 h-5 text-[#5C6472] mb-2" />
        <p className="text-[12px] font-medium text-[#8C95A4]">No Node Selected</p>
        <p className="text-[11px] text-[#5C6472] mt-1">
          Select any node on the canvas to inspect or edit its parameters.
        </p>
      </aside>
    );
  }

  const updateKey = (key: string, value: unknown) => {
    onUpdateConfig(node.id, {
      ...node.config,
      [key]: value,
    });
  };

  const entries = Object.entries(node.config ?? {});

  return (
    <aside className="w-full lg:w-[272px] shrink-0 rounded-md border border-[#222834] bg-[#101319] p-3 flex flex-col gap-3">
      {/* Header */}
      <div className="flex items-start justify-between gap-2 pb-2.5 border-b border-[#222834]">
        <div className="min-w-0">
          <div className="flex items-center gap-1.5">
            <span className="text-[12px] font-semibold text-[#ECEEF2] truncate">
              {node.label || node.id}
            </span>
          </div>
          <div className="flex items-center gap-1.5 mt-1">
            <span className="text-[10px] font-mono text-[#8C95A4] bg-[#090B0F] border border-[#222834] rounded px-1.5 py-0.5">
              {node.id}
            </span>
            <span className="text-[10px] font-mono text-[#3D9CA8] bg-[#3D9CA8]/10 border border-[#3D9CA8]/30 rounded px-1.5 py-0.5 uppercase">
              {node.type}
            </span>
          </div>
        </div>
        {onClose && (
          <button
            type="button"
            onClick={onClose}
            aria-label="Close inspector"
            className="p-1 rounded text-[#5C6472] hover:text-[#ECEEF2] hover:bg-[#161B24] cursor-pointer"
          >
            <X className="w-3.5 h-3.5" />
          </button>
        )}
      </div>

      {/* Config Fields */}
      <div className="flex flex-col gap-2.5">
        {entries.length === 0 ? (
          <p className="text-[11px] text-[#5C6472]">No configurable parameters on this node.</p>
        ) : (
          entries.map(([key, val]) => {
            if (key in SLIDER_FIELDS && typeof val === 'number') {
              const spec = SLIDER_FIELDS[key];
              return (
                <div key={key} className="flex flex-col gap-1">
                  <div className="flex items-center justify-between text-[11px]">
                    <span className="text-[#8C95A4]">{spec.label}</span>
                    <span className="font-mono text-[#ECEEF2]">{val.toFixed(2)}</span>
                  </div>
                  <input
                    type="range"
                    min={spec.min}
                    max={spec.max}
                    step={spec.step}
                    value={val}
                    onChange={(e) => updateKey(key, parseFloat(e.target.value))}
                    className="w-full accent-[#4B83E8] cursor-pointer"
                  />
                </div>
              );
            }

            if (typeof val === 'boolean') {
              return (
                <label
                  key={key}
                  className="flex items-center justify-between gap-2 rounded border border-[#222834] bg-[#090B0F] px-2.5 py-1.5 cursor-pointer"
                >
                  <span className="text-[11px] font-mono text-[#8C95A4]">{key}</span>
                  <input
                    type="checkbox"
                    checked={val}
                    onChange={(e) => updateKey(key, e.target.checked)}
                    className="accent-[#34A87A] cursor-pointer"
                  />
                </label>
              );
            }

            if (typeof val === 'number') {
              return (
                <div key={key} className="flex flex-col gap-1">
                  <label className="text-[11px] font-mono text-[#8C95A4]">{key}</label>
                  <input
                    type="number"
                    value={val}
                    onChange={(e) => {
                      const parsed = Number(e.target.value);
                      if (!Number.isNaN(parsed)) updateKey(key, parsed);
                    }}
                    className="w-full rounded border border-[#222834] bg-[#090B0F] px-2 py-1.5 text-[11px] font-mono text-[#ECEEF2] focus:outline-none focus:border-[#2E3646]"
                  />
                </div>
              );
            }

            if (key === 'provider') {
              return (
                <div key={key} className="flex flex-col gap-1">
                  <label className="text-[11px] font-mono text-[#8C95A4]">provider</label>
                  <select
                    value={String(val)}
                    onChange={(e) => updateKey(key, e.target.value)}
                    className="w-full rounded border border-[#222834] bg-[#090B0F] px-2 py-1.5 text-[11px] font-mono text-[#ECEEF2] focus:outline-none focus:border-[#2E3646]"
                  >
                    <option value="groq">groq</option>
                    <option value="gemini">gemini</option>
                    <option value="openai">openai</option>
                    <option value="ollama">ollama</option>
                  </select>
                </div>
              );
            }

            return (
              <div key={key} className="flex flex-col gap-1">
                <label className="text-[11px] font-mono text-[#8C95A4]">{key}</label>
                <input
                  type="text"
                  value={String(val ?? '')}
                  onChange={(e) => updateKey(key, e.target.value)}
                  className="w-full rounded border border-[#222834] bg-[#090B0F] px-2 py-1.5 text-[11px] font-mono text-[#ECEEF2] focus:outline-none focus:border-[#2E3646]"
                />
              </div>
            );
          })
        )}
      </div>

      {/* Delete Node */}
      <div className="pt-2.5 border-t border-[#222834]">
        <button
          type="button"
          onClick={() => onDeleteNode(node.id)}
          className="w-full inline-flex items-center justify-center gap-1.5 px-2.5 py-1.5 rounded border border-[#D94A4A]/40 bg-[#D94A4A]/10 hover:bg-[#D94A4A]/20 text-[11px] font-medium text-[#D94A4A] cursor-pointer transition-colors"
        >
          <Trash2 className="w-3.5 h-3.5" />
          <span>Delete Node</span>
        </button>
      </div>
    </aside>
  );
};
