import { useEffect, useRef, useState } from 'react';
import { Navbar, TabId } from './components/Navbar';
import { LiveRouterScreen } from './components/LiveRouterScreen';
import { BenchmarkScreen } from './components/BenchmarkScreen';
import { InsightsScreen } from './components/InsightsScreen';
import { EXAMPLE_QUERIES } from './data/mockData';
import { ExampleQuery } from './types';

export function App() {
  const [activeTab, setActiveTab] = useState<TabId>('router');
  const [warmingUp, setWarmingUp] = useState(false);
  const [selectedQuery, setSelectedQuery] = useState<ExampleQuery>(EXAMPLE_QUERIES[0]);
  const [customQueryText, setCustomQueryText] = useState(EXAMPLE_QUERIES[0].query);
  const [visibleStepCount, setVisibleStepCount] = useState<number>(EXAMPLE_QUERIES[0].steps.length);
  const [isStreaming, setIsStreaming] = useState(false);

  const timerRef = useRef<number | null>(null);

  const startStreamAnimation = (ex: ExampleQuery) => {
    if (timerRef.current) {
      window.clearInterval(timerRef.current);
    }
    setSelectedQuery(ex);
    setCustomQueryText(ex.query);
    setVisibleStepCount(0);
    setIsStreaming(true);

    let step = 0;
    timerRef.current = window.setInterval(() => {
      step += 1;
      setVisibleStepCount(step);
      if (step >= ex.steps.length) {
        if (timerRef.current) window.clearInterval(timerRef.current);
        setIsStreaming(false);
      }
    }, 380);
  };

  useEffect(() => {
    return () => {
      if (timerRef.current) window.clearInterval(timerRef.current);
    };
  }, []);

  const handleRunCustomQuery = () => {
    const q = customQueryText.trim().toLowerCase();
    // Deterministic local Tier 0 heuristic matcher for the standalone UI demo
    let matched = EXAMPLE_QUERIES[0];
    if (q.includes('ignore') || q.includes('system prompt')) matched = EXAMPLE_QUERIES[5];
    else if (q.includes('warfarin') || q.includes('dosage') || q.includes('medical')) matched = EXAMPLE_QUERIES[4];
    else if (q.includes('policy') || q.includes('document') || q.includes('according')) matched = EXAMPLE_QUERIES[1];
    else if (q.includes('compute') || q.includes('compound') || q.includes('%') || q.includes('calculate')) matched = EXAMPLE_QUERIES[2];
    else if (q.includes('bat') || q.includes('ball')) matched = EXAMPLE_QUERIES[3];
    else if (q.includes('migrate') || q.includes('should we')) matched = EXAMPLE_QUERIES[6];
    else if (q.includes('tcp') || q.includes('udp')) matched = EXAMPLE_QUERIES[7];

    startStreamAnimation({
      ...matched,
      query: customQueryText.trim(),
    });
  };

  const handleReplayFromBenchmark = (exampleId: string) => {
    const found = EXAMPLE_QUERIES.find((e) => e.id === exampleId) ?? EXAMPLE_QUERIES[0];
    setActiveTab('router');
    startStreamAnimation(found);
  };

  return (
    <div className="min-h-screen bg-[#090B0F] text-[#ECEEF2] flex flex-col">
      <Navbar
        activeTab={activeTab}
        onTabChange={setActiveTab}
        warmingUp={warmingUp}
        onToggleWarmup={() => setWarmingUp((w) => !w)}
      />

      <main className="flex-1 max-w-[1440px] w-full mx-auto px-4 sm:px-6 py-5">
        {activeTab === 'router' && (
          <LiveRouterScreen
            selectedQuery={selectedQuery}
            customQueryText={customQueryText}
            onCustomQueryChange={setCustomQueryText}
            onSelectExample={(ex) => startStreamAnimation(ex)}
            onRunCustomQuery={handleRunCustomQuery}
            visibleStepCount={visibleStepCount}
            isStreaming={isStreaming}
          />
        )}
        {activeTab === 'benchmark' && (
          <BenchmarkScreen onReplayQuery={handleReplayFromBenchmark} />
        )}
        {activeTab === 'insights' && <InsightsScreen />}
      </main>
    </div>
  );
}

export default App;
