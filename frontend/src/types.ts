export type PathId = 'A' | 'B' | 'C' | 'CACHE';

export interface Tier0Vector {
  reasoning_depth: number;
  needs_retrieval: number;
  needs_tool: number;
  domain_risk: number;
  uncertainty: number;
  inference_ms: number;
}

export interface TraceNodeStep {
  id: string;
  label: string;
  sublabel: string;
  path: PathId;
  model?: string;
  latency_ms: number;
  tokens_in: number;
  tokens_out: number;
  cost_usd: number;
  status: 'ok' | 'escalated' | 'blocked' | 'cached';
}

export interface EscalationEvent {
  from: PathId;
  to: PathId;
  reason: string;
  confidence: number;
  extra_cost_usd: number;
  extra_ms: number;
}

export interface ExampleQuery {
  id: string;
  tag: string;
  category: 'easy' | 'retrieval' | 'math' | 'risky' | 'injection' | 'ambiguous' | 'escalation' | 'cache';
  query: string;
  tier0: Tier0Vector;
  initial_path: PathId;
  final_path: PathId;
  escalated: boolean;
  escalation?: EscalationEvent;
  steps: TraceNodeStep[];
  answer: string;
  confidence: number;
  self_consistency: string;
  hedging: string;
  verifier_note?: string;
  total_latency_ms: number;
  total_tokens_in: number;
  total_tokens_out: number;
  total_cost_usd: number;
  baseline_cost_usd: number;
  baseline_latency_ms: number;
}

export interface BenchmarkRow {
  id: number;
  category: 'Trivial' | 'Retrieval' | 'Math & Tools' | 'Multi-step' | 'Adversarial';
  query: string;
  path: PathId;
  escalated: boolean;
  escalation_label?: string;
  router_correct: boolean;
  baseline_correct: boolean;
  router_ms: number;
  baseline_ms: number;
  router_cost_usd: number;
  baseline_cost_usd: number;
  tier0: Tier0Vector;
  replay_example_id: string;
}

export interface FailureCase {
  id: number;
  query: string;
  category: string;
  path: PathId;
  confidence: number;
  reason: string;
  lesson: string;
}

export interface PolicyThresholds {
  reasoning_depth_b: number;
  needs_retrieval_b: number;
  needs_tool_c: number;
  domain_risk_c: number;
  confidence_threshold: number;
}
