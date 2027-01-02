// A picture of named boxes and the arrows between them. It places what it is given in one column, in the given order,
// and knows no record. The caller shows the same content as a list or table for a screen reader.

export interface GraphNode {
  id: string;
  title: string;
  /** Short words under the title. */
  note: string;
  /** A box that stands for something that does not exist yet or is withdrawn: a dashed outline. */
  dashed?: boolean;
}

export interface GraphEdge {
  from: string;
  to: string;
  label: string;
  /** A broken or doubtful arrow: a dashed line. The label says why. */
  dashed?: boolean;
}

const WIDTH = 300;
const HEIGHT = 48;
const GAP = 24;
const ARC = 60;
const LABEL = 320;

export function Graph({ label, nodes, edges }: { label: string; nodes: GraphNode[]; edges: GraphEdge[] }) {
  const top = new Map(nodes.map((node, index) => [node.id, index * (HEIGHT + GAP) + 1]));
  const height = nodes.length * (HEIGHT + GAP);
  const width = WIDTH + ARC * 2 + LABEL;
  return (
    <div className="graph-scroll">
      <svg className="graph" role="img" aria-label={label} viewBox={`0 0 ${width} ${height}`} width={width}>
        <defs>
          <marker id="graph-arrow" viewBox="0 0 8 8" refX="7" refY="4" markerWidth="8" markerHeight="8" orient="auto">
            <path d="M0,0 L8,4 L0,8 z" />
          </marker>
        </defs>
        {nodes.map((node) => (
          <g key={node.id} className={node.dashed ? "graph-node graph-dashed" : "graph-node"}>
            <rect x={1} y={top.get(node.id)} width={WIDTH} height={HEIGHT} rx={6} />
            <text x={10} y={(top.get(node.id) ?? 0) + 19}>
              {node.title}
            </text>
            <text x={10} y={(top.get(node.id) ?? 0) + 38} className="graph-note">
              {node.note}
            </text>
          </g>
        ))}
        {edges.map((edge, index) => {
          const from = top.get(edge.from);
          const to = top.get(edge.to);
          if (from === undefined || to === undefined) {
            return null;
          }
          // Each arrow bows a little further out, so two arrows between the same boxes stay apart.
          const bow = WIDTH + ARC + (index % 4) * 16;
          const start = from + HEIGHT / 2;
          const end = to + HEIGHT / 2 + (from === to ? 10 : 0);
          return (
            <g key={`${edge.from} ${edge.to} ${edge.label}`} className={edge.dashed ? "graph-dashed" : undefined}>
              <path
                className="graph-edge"
                d={`M${WIDTH},${start} C${bow},${start} ${bow},${end} ${WIDTH},${end}`}
                markerEnd="url(#graph-arrow)"
              />
              <text x={bow + 8} y={(start + end) / 2 + 4} className="graph-note">
                {edge.label}
              </text>
            </g>
          );
        })}
      </svg>
    </div>
  );
}
