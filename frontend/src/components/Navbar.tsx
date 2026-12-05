import React from 'react';
import { Activity, BarChart3, GitBranch, Sliders } from 'lucide-react';

export type TabId = 'router' | 'benchmark' | 'insights';

interface NavbarProps {
  activeTab: TabId;
  onTabChange: (tab: TabId) => void;
  warmingUp: boolean;
  onToggleWarmup: () => void;
}

export const Navbar: React.FC<NavbarProps> = ({
  activeTab,
  onTabChange,
  warmingUp,
  onToggleWarmup,
}) => {
  const tabs: { id: TabId; label: string; icon: React.ReactNode }[] = [
    { id: 'router', label: 'Live Router', icon: <GitBranch className="w-3.5 h-3.5" /> },
    { id: 'benchmark', label: 'Benchmark (50)', icon: <BarChart3 className="w-3.5 h-3.5" /> },
    { id: 'insights', label: 'Policy & Insights', icon: <Sliders className="w-3.5 h-3.5" /> },
  ];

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
          </nav>
        </div>

        <div className="hidden md:flex items-center gap-3 text-[12px]">
          <button
            onClick={onToggleWarmup}
            title="Click to preview cold-start warm-up state"
            className="flex items-center gap-2 px-2.5 py-1 rounded border border-[#222834] bg-[#101319] hover:border-[#2E3646] transition-colors cursor-pointer"
          >
            <span
              className={`w-2 h-2 rounded-full ${
                warmingUp ? 'bg-[#D99126] animate-pulse' : 'bg-[#34A87A]'
              }`}
            />
            <span className="font-mono text-[#8C95A4]">
              {warmingUp ? 'API: Warming up (~15s)' : 'API: Ready (11ms)'}
            </span>
          </button>
          <span className="text-[#5C6472] font-mono">
            Cost at list price · Dec 2026
          </span>
        </div>
      </div>

      {warmingUp && (
        <div className="border-t border-[#D99126]/30 bg-[#D99126]/10 px-4 py-1.5 text-center text-[12px] text-[#E6C17A]">
          Inference backend is waking from free-tier sleep (~15s). Stored benchmark results and cached replays remain available.
        </div>
      )}
    </header>
  );
};
