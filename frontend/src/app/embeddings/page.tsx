"use client";

import { useEffect, useMemo, useState } from "react";
import { apiOffline, getJson } from "@/lib/api";
import type { EmbeddingTeam } from "@/lib/types";
import { COMMUNITY_COLORS, OfflineBanner, PageHeader, Panel } from "@/components/ui";

interface EmbeddingsArtifact {
  teams: EmbeddingTeam[];
  methods: string[];
  gnn_arch: string;
}

export default function Embeddings() {
  const [data, setData] = useState<EmbeddingsArtifact | null>(null);
  const [method, setMethod] = useState<string>("tsne");
  const [hover, setHover] = useState<EmbeddingTeam | null>(null);
  const [offline, setOffline] = useState(false);

  useEffect(() => {
    getJson<EmbeddingsArtifact>("/api/embeddings", "embeddings.json")
      .then((d) => {
        setData(d);
        setOffline(apiOffline());
      })
      .catch(console.error);
  }, []);

  const points = useMemo(() => {
    if (!data) return [];
    const coords = data.teams
      .map((t) => ({ t, xy: t[method as "pca" | "tsne" | "umap"] as [number, number] | undefined }))
      .filter((p): p is { t: EmbeddingTeam; xy: [number, number] } => !!p.xy);
    const xs = coords.map((p) => p.xy[0]);
    const ys = coords.map((p) => p.xy[1]);
    const [x0, x1] = [Math.min(...xs), Math.max(...xs)];
    const [y0, y1] = [Math.min(...ys), Math.max(...ys)];
    return coords.map(({ t, xy }) => ({
      t,
      x: (5 + (90 * (xy[0] - x0)) / (x1 - x0)),
      y: (5 + (90 * (xy[1] - y0)) / (y1 - y0)),
    }));
  }, [data, method]);

  if (!data) return <div className="text-dim text-sm">loading…</div>;

  return (
    <div>
      <OfflineBanner show={offline} />
      <PageHeader
        title="Learned team embeddings"
        subtitle={`32-dimensional team vectors from the ${data.gnn_arch.toUpperCase()} encoder, projected to 2D. Clusters emerge from match topology and playing strength — no geography was given to the model.`}
        right={
          <div className="flex gap-1">
            {data.methods.map((m) => (
              <button
                key={m}
                onClick={() => setMethod(m)}
                className={`panel px-3 py-1.5 text-[12px] uppercase num ${
                  method === m ? "text-accent border-accent/50" : "text-dim hover:text-ink"
                }`}
              >
                {m}
              </button>
            ))}
          </div>
        }
      />
      <div className="grid grid-cols-1 lg:grid-cols-4 gap-4">
        <Panel className="lg:col-span-3">
          <div className="relative w-full" style={{ paddingBottom: "62%" }}>
            <svg viewBox="0 0 100 62" className="absolute inset-0 w-full h-full">
              {points.map((p) => (
                <circle
                  key={p.t.team}
                  cx={p.x}
                  cy={p.y * 0.62}
                  r={Math.max(0.3, 0.35 + (p.t.elo - 1300) / 1400)}
                  fill={COMMUNITY_COLORS[p.t.community % COMMUNITY_COLORS.length]}
                  fillOpacity={hover && hover.team !== p.t.team ? 0.25 : 0.9}
                  stroke="#07090d"
                  strokeWidth={0.08}
                  onMouseEnter={() => setHover(p.t)}
                  onMouseLeave={() => setHover(null)}
                  style={{ cursor: "pointer", transition: "fill-opacity 120ms" }}
                />
              ))}
              {points
                .filter((p) => p.t.elo > 1950)
                .map((p) => (
                  <text
                    key={`l-${p.t.team}`}
                    x={p.x + 1}
                    y={p.y * 0.62 + 0.4}
                    fontSize={1.4}
                    fill="#8b98a9"
                    fontFamily="var(--font-mono)"
                    pointerEvents="none"
                  >
                    {p.t.team}
                  </text>
                ))}
            </svg>
          </div>
        </Panel>
        <Panel title="inspector">
          {hover ? (
            <div className="space-y-2 text-[13px]">
              <div className="text-base font-medium">{hover.team}</div>
              <div className="flex justify-between">
                <span className="text-dim">Elo</span>
                <span className="num">{Math.round(hover.elo)}</span>
              </div>
              <div className="flex justify-between">
                <span className="text-dim">graph community</span>
                <span
                  className="num px-1.5 rounded-sm"
                  style={{ background: COMMUNITY_COLORS[hover.community % COMMUNITY_COLORS.length], color: "#06281c" }}
                >
                  #{hover.community}
                </span>
              </div>
            </div>
          ) : (
            <p className="text-[12px] text-faint">
              Hover a point. Size encodes Elo; color encodes the modularity community of the match
              graph. Compare PCA (global variance), t-SNE (local neighborhoods), and UMAP (both).
            </p>
          )}
        </Panel>
      </div>
    </div>
  );
}
