import React, { useMemo } from 'react';
import {
  ReactFlow,
  Background,
  Controls,
  Node,
  Edge,
  Position,
  MarkerType,
  Handle,
  NodeProps,
} from '@xyflow/react';
import { ExampleQuery, PathId, TraceNodeStep } from '../types';

const PATH_COLORS: Record<PathId, { border: string; text: string; bg: string }> = {
  A: { border: '#34A87A', text: '#34A87A', bg: '#34A87A14' },
  B: { border: '#4B83E8', text: '#4B83E8', bg: '#4B83E814' },
  C: { border: '#D99126', text: '#D99126', bg: '#D9912614' },
  CACHE: { border: '#3D9CA8', text: '#3D9CA8', bg: '#3D9CA814' },
};

interface CustomNodeData extends Record<string, unknown> {
  label: string;
  sublabel: string;
  path: PathId;
  latency_ms?: number;
  cost_usd?: number;
  active: boolean;
  completed: boolean;
  status: 'ok' | 'escalated' | 'blocked' | 'cached' | 'idle';
}

const TraceNode: React.FC<NodeProps<Node<CustomNodeData>>> = ({ data }) => {
  const palette = PATH_COLORS[data.path];
  const isEscalated = data.status === 'escalated' || data.status === 'blocked';

  let borderColor = '#222834';
  let bgColor = '#101319';
  if (isEscalated && (data.active || data.completed)) {
    borderColor = '#D94A4A';
    bgColor = '#D94A4A12';
  } else if (data.active) {
    borderColor = palette.border;
    bgColor = '#161B24';
  } else if (data.completed) {
    borderColor = `${palette.border}99`;
    bgColor = palette.bg;
  }

  return (
    <div
      style={{ borderColor, backgroundColor: bgColor }}
      className="w-[188px] rounded-md border px-3 py-2.5 transition-all duration-200"
    >
      <Handle type="target" position={Position.Top} className="!bg-[#2E3646] !w-2 !h-2 !border-0" />
      <div className="flex items-center justify-between gap-2 mb-1">
        <span className="text-[12px] font-semibold text-[#ECEEF2] truncate">{data.label}</span>
        <span
          style={{
            color: isEscalated ? '#D94A4A' : palette.text,
            borderColor: isEscalated ? '#D94A4A44' : `${palette.border}44`,
          }}
          className="text-[10px] font-mono px-1.5 py-0.5 rounded border uppercase"
        >
          {data.status === 'escalated' ? 'ESC' : data.status === 'blocked' ? 'BLOCK' : data.path}
        </span>
      </div>
      <div className="text-[11px] text-[#8C95A4] truncate">{data.sublabel}</div>
      {(data.completed || data.active) && data.latency_ms !== undefined && (
        <div className="mt-2 pt-1.5 border-t border-[#222834] flex items-center justify-between text-[10px] font-mono text-[#8C95A4]">
          <span>{data.latency_ms} ms</span>
          <span>${(data.cost_usd ?? 0).toFixed(6)}</span>
        </div>
      )}
      <Handle type="source" position={Position.Bottom} className="!bg-[#2E3646] !w-2 !h-2 !border-0" />
    </div>
  );
};

const nodeTypes = { traceNode: TraceNode };

interface DagCanvasProps {
  queryData: ExampleQuery;
  visibleStepCount: number;
  isStreaming: boolean;
}

export const DagCanvas: React.FC<DagCanvasProps> = ({
  queryData,
  visibleStepCount,
  isStreaming,
}) => {
  const { nodes, edges } = useMemo(() => {
    const steps: TraceNodeStep[] = queryData.steps;
    const builtNodes: Node<CustomNodeData>[] = [
      {
        id: 'input-query',
        type: 'traceNode',
        position: { x: 210, y: 16 },
        data: {
          label: 'Incoming Query',
          sublabel: `${queryData.query.slice(0, 26)}...`,
          path: queryData.initial_path,
          active: visibleStepCount === 0 && isStreaming,
          completed: visibleStepCount >= 1,
          status: 'ok',
        },
      },
    ];

    const builtEdges: Edge[] = [];
    const escIndex = steps.findIndex((s) => s.status === 'escalated');

    steps.forEach((step, idx) => {
      const isCompleted = idx < visibleStepCount;
      const isActive = idx === visibleStepCount && isStreaming;

      // Layout: if escalated, shift post-escalation nodes to a parallel right column
      const isPostEscalation = escIndex !== -1 && idx > escIndex + 1;
      const colX = isPostEscalation ? 340 : escIndex !== -1 ? 80 : 210;
      const rowY = isPostEscalation
        ? 110 + (idx - (escIndex + 2)) * 96
        : 110 + idx * 96;

      builtNodes.push({
        id: step.id,
        type: 'traceNode',
        position: { x: colX, y: rowY },
        data: {
          label: step.label,
          sublabel: step.sublabel,
          path: step.path,
          latency_ms: step.latency_ms,
          cost_usd: step.cost_usd,
          active: isActive,
          completed: isCompleted,
          status: isCompleted || isActive ? step.status : 'idle',
        },
      });

      const sourceId = idx === 0 ? 'input-query' : steps[idx - 1].id;
      const isEscalationEdge =
        escIndex !== -1 && idx === escIndex + 2;

      const edgeColor = isEscalationEdge
        ? '#D94A4A'
        : isCompleted
          ? PATH_COLORS[step.path].border
          : '#2E3646';

      builtEdges.push({
        id: `e-${sourceId}-${step.id}`,
        source: sourceId,
        target: step.id,
        animated: isActive || (isEscalationEdge && isCompleted),
        style: {
          stroke: edgeColor,
          strokeWidth: isEscalationEdge ? 2 : 1.5,
          strokeDasharray: isEscalationEdge ? '5 4' : undefined,
          opacity: isCompleted || isActive ? 1 : 0.35,
        },
        markerEnd: {
          type: MarkerType.ArrowClosed,
          color: edgeColor,
          width: 14,
          height: 14,
        },
        label: isEscalationEdge && isCompleted ? 'ESCALATE' : undefined,
        labelStyle: isEscalationEdge
          ? { fill: '#D94A4A', fontSize: 10, fontFamily: 'JetBrains Mono', fontWeight: 600 }
          : undefined,
        labelBgStyle: isEscalationEdge
          ? { fill: '#101319', stroke: '#D94A4A', strokeWidth: 1 }
          : undefined,
      });
    });

    return { nodes: builtNodes, edges: builtEdges };
  }, [queryData.id, queryData.query, queryData.initial_path, queryData.steps, visibleStepCount, isStreaming]);

  return (
    <div className="w-full h-[460px] lg:h-[520px] rounded-md border border-[#222834] bg-[#0B0D12] relative overflow-hidden">
      <div className="absolute top-3 left-3 z-10 flex items-center gap-2 px-2.5 py-1 rounded border border-[#222834] bg-[#101319]/90 text-[11px] font-mono text-[#8C95A4]">
        <span>EXECUTION DAG</span>
        <span className="text-[#5C6472]">·</span>
        <span>{queryData.steps.length} nodes</span>
        {queryData.escalated && (
          <>
            <span className="text-[#5C6472]">·</span>
            <span className="text-[#D94A4A]">Rerouted {queryData.escalation?.from} → {queryData.escalation?.to}</span>
          </>
        )}
      </div>

      <ReactFlow
        nodes={nodes}
        edges={edges}
        nodeTypes={nodeTypes}
        fitView
        fitViewOptions={{ padding: 0.2 }}
        proOptions={{ hideAttribution: true }}
        nodesDraggable={false}
        nodesConnectable={false}
        panOnDrag={true}
        zoomOnScroll={false}
      >
        <Background color="#1A202C" gap={20} size={1} />
        <Controls showInteractive={false} />
      </ReactFlow>
    </div>
  );
};
