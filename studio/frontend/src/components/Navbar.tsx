import React, { useState } from 'react';
import { Activity, ExternalLink, GitBranch, KeyRound, Sliders, X } from 'lucide-react';
import { getApiUrl, getBearerToken, setApiUrl, setBearerToken } from '../api/client';

export type TabId = 'router' | 'insights';

interface NavbarProps {
  activeTab: TabId;
  onTabChange: (tab: TabId) => void;
  apiConnected: boolean;
  apiLatencyMs: number | null;
  onRefreshHealth: () => void;
}

export const Navbar: React.FC<NavbarProps> = ({
  activeTab,
  onTabChange,
  apiConnected,
  apiLatencyMs,
  onRefreshHealth,
}) => {
  const [showConnect, setShowConnect] = useState(false);
  const [apiUrlInput, setApiUrlInput] = useState(() => getApiUrl());
  const [tokenInput, setTokenInput] = useState(() => getBearerToken());

  const tabs: { id: TabId; label: string; icon: React.ReactNode }[] = [
    { id: 'router', label: 'Live Router', icon: <GitBranch className="w-3.5 h-3.5" /> },
    { id: 'insights', label: 'Policy & Insights', icon: <Sliders className="w-3.5 h-3.5" /> },
  ];

  const handleSaveConnect = (e: React.FormEvent) => {
    e.preventDefault();
    setApiUrl(apiUrlInput);
    setBearerToken(tokenInput);
    onRefreshHealth();
    setShowConnect(false);
  };

  return (
    <header className="sticky top-0 z-30 border-b border-[#222834] bg-[#090B0F]/95 backdrop-blur-sm">
      <div className="max-w-[1440px] mx-auto px-4 sm:px-6 h-13 flex items-center justify-between gap-4">
        <div className="flex items-center gap-6">
          <div className="flex items-center gap-2.5">
            <div className="w-6 h-6 rounded border border-[#2E3646] bg-[#161B24] flex items-center justify-center">
              <Activity className="w-3.5 h-3.5 text-[#ECEEF2]" />
            </div>
            <span className="text-[14px] font-semibold tracking-tight text-[#ECEEF2]">
              NeuroRoute
            </span>
            <span className="hidden sm:inline-block text-[11px] font-mono text-[#5C6472] border border-[#222834] rounded px-1.5 py-0.5 bg-[#101319]">
              SNH-AI-02
            </span>
          </div>

          <nav className="flex items-center gap-1" aria-label="Primary">
            {tabs.map((tab) => {
              const isActive = activeTab === tab.id;
              return (
                <button
                  key={tab.id}
                  onClick={() => onTabChange(tab.id)}
                  className={`flex items-center gap-1.5 px-3 py-1.5 rounded text-[13px] font-medium transition-colors cursor-pointer ${
                    isActive
                      ? 'bg-[#161B24] text-[#ECEEF2] border border-[#2E3646]'
                      : 'text-[#8C95A4] hover:text-[#ECEEF2] border border-transparent'
                  }`}
                >
                  {tab.icon}
                  <span>{tab.label}</span>
                </button>
              );
            })}
            <a
              href="/benchmark-report/"
              target="_blank"
              rel="noreferrer"
              className="flex items-center gap-1.5 px-3 py-1.5 rounded text-[13px] font-medium text-[#8C95A4] hover:text-[#ECEEF2] border border-transparent transition-colors"
            >
              <span>Benchmark Report</span>
              <ExternalLink className="w-3 h-3" />
            </a>
          </nav>
        </div>

        <div className="relative flex items-center gap-2.5 text-[12px]">
          <button
            type="button"
            onClick={() => onRefreshHealth()}
            title="Click to re-check GET /health"
            className="hidden sm:flex items-center gap-2 px-2.5 py-1 rounded border border-[#222834] bg-[#101319] hover:border-[#2E3646] transition-colors cursor-pointer"
          >
            <span
              className={`w-2 h-2 rounded-full ${
                apiConnected ? 'bg-[#34A87A]' : 'bg-[#D99126]'
              }`}
            />
            <span className="font-mono text-[#8C95A4]">
              {apiConnected
                ? `API: Ready (${apiLatencyMs ?? 1}ms)`
                : 'API: Offline (Demo Mode)'}
            </span>
          </button>

          <button
            type="button"
            onClick={() => setShowConnect((v) => !v)}
            className="flex items-center gap-1.5 px-2.5 py-1 rounded border border-[#2E3646] bg-[#161B24] hover:border-[#4B83E8]/60 text-[12px] font-medium text-[#ECEEF2] transition-colors cursor-pointer"
          >
            <KeyRound className="w-3.5 h-3.5 text-[#4B83E8]" />
            <span>Connect Local API</span>
          </button>

          {showConnect && (
            <form
              onSubmit={handleSaveConnect}
              className="absolute right-0 top-10 w-80 rounded-md border border-[#2E3646] bg-[#101319] p-3.5 shadow-xl space-y-3 z-50"
            >
              <div className="flex items-center justify-between border-b border-[#222834] pb-2">
                <span className="text-[12px] font-semibold text-[#ECEEF2]">
                  Local Sidecar Connection
                </span>
                <button
                  type="button"
                  onClick={() => setShowConnect(false)}
                  className="text-[#5C6472] hover:text-[#ECEEF2] cursor-pointer"
                >
                  <X className="w-3.5 h-3.5" />
                </button>
              </div>
              <div className="space-y-1">
                <label className="text-[11px] font-mono text-[#8C95A4]">API Base URL</label>
                <input
                  type="text"
                  value={apiUrlInput}
                  onChange={(e) => setApiUrlInput(e.target.value)}
                  placeholder="http://127.0.0.1:4000"
                  className="w-full rounded border border-[#222834] bg-[#090B0F] px-2.5 py-1.5 text-[11px] font-mono text-[#ECEEF2] focus:outline-none focus:border-[#4B83E8]"
                />
              </div>
              <div className="space-y-1">
                <label className="text-[11px] font-mono text-[#8C95A4]">
                  Bearer Token (nr_local_...)
                </label>
                <input
                  type="password"
                  value={tokenInput}
                  onChange={(e) => setTokenInput(e.target.value)}
                  placeholder="nr_local_..."
                  className="w-full rounded border border-[#222834] bg-[#090B0F] px-2.5 py-1.5 text-[11px] font-mono text-[#ECEEF2] focus:outline-none focus:border-[#4B83E8]"
                />
              </div>
              <button
                type="submit"
                className="w-full py-1.5 rounded bg-[#ECEEF2] hover:bg-white text-[#090B0F] text-[12px] font-semibold cursor-pointer transition-colors"
              >
                Save &amp; Check Health
              </button>
            </form>
          )}
        </div>
      </div>
    </header>
  );
};
