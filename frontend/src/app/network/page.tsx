"use client";

import { useEffect, useMemo, useRef, useState } from "react";
import * as d3 from "d3";
import { apiOffline, getJson } from "@/lib/api";
import type { GraphArtifact } from "@/lib/types";
import { COMMUNITY_COLORS, OfflineBanner, PageHeader, Panel } from "@/components/ui";

interface SimNode extends d3.SimulationNodeDatum {
  id: string;
  elo: number;
  community: number;
  degree: number;
}
type SimLink = d3.SimulationLinkDatum<SimNode> & { weight: number; matches: number };
type Influence = Record<string, { team: string; attention: number }[]>;

export default function Network() {
  const svgRef = useRef<SVGSVGElement>(null);
  const [graph, setGraph] = useState<GraphArtifact | null>(null);
  const [influence, setInfluence] = useState<Influence>({});
  const [minWeight, setMinWeight] = useState(2.5);
  const [minElo, setMinElo] = useState(1550);
  const [selected, setSelected] = useState<string | null>(null);
  const [offline, setOffline] = useState(false);

  useEffect(() => {
    Promise.all([
      getJson<GraphArtifact>("/api/graph", "graph.json"),
      getJson<Influence>("/api/influence", "influence.json"),
    ])
      .then(([g, inf]) => {
        setGraph(g);
        setInfluence(inf);
        setOffline(apiOffline());
      })
      .catch(console.error);
  }, []);

  const filtered = useMemo(() => {
    if (!graph) return null;
    const nodes = graph.nodes.filter((n) => n.elo >= minElo);
    const keep = new Set(nodes.map((n) => n.id));
    const links = graph.links.filter(
      (l) => l.weight >= minWeight && keep.has(l.source as string) && keep.has(l.target as string),
    );
    return { nodes, links };
  }, [graph, minWeight, minElo]);

  useEffect(() => {
    if (!filtered || !svgRef.current) return;
    const svg = d3.select(svgRef.current);
    svg.selectAll("*").remove();
    const width = svgRef.current.clientWidth;
    const height = 640;

    const nodes: SimNode[] = filtered.nodes.map((n) => ({ ...n }));
    const links: SimLink[] = filtered.links.map((l) => ({ ...l }));

    const container = svg.append("g");
    svg.call(
      d3
        .zoom<SVGSVGElement, unknown>()
        .scaleExtent([0.3, 6])
        .on("zoom", (ev) => container.attr("transform", ev.transform)),
    );

    const sim = d3
      .forceSimulation(nodes)
      .force(
        "link",
        d3
          .forceLink<SimNode, SimLink>(links)
          .id((d) => d.id)
          .strength((l) => Math.min(1, l.weight / 18)),
      )
      .force("charge", d3.forceManyBody().strength(-60))
      .force("center", d3.forceCenter(width / 2, height / 2))
      .force("collide", d3.forceCollide<SimNode>().radius((d) => 4 + (d.elo - 1300) / 90));

    const link = container
      .append("g")
      .selectAll("line")
      .data(links)
      .join("line")
      .attr("stroke", "#2a3441")
      .attr("stroke-opacity", 0.45)
      .attr("stroke-width", (d) => Math.min(3, d.weight / 8));

    const node = container
      .append("g")
      .selectAll<SVGCircleElement, SimNode>("circle")
      .data(nodes)
      .join("circle")
      .attr("r", (d) => 3.5 + (d.elo - 1300) / 80)
      .attr("fill", (d) => COMMUNITY_COLORS[d.community % COMMUNITY_COLORS.length])
      .attr("fill-opacity", 0.85)
      .attr("stroke", "#07090d")
      .attr("stroke-width", 1)
      .style("cursor", "pointer")
      .on("click", (_, d) => setSelected(d.id))
      .call(
        d3
          .drag<SVGCircleElement, SimNode>()
          .on("start", (ev, d) => {
            if (!ev.active) sim.alphaTarget(0.25).restart();
            d.fx = d.x;
            d.fy = d.y;
          })
          .on("drag", (ev, d) => {
            d.fx = ev.x;
            d.fy = ev.y;
          })
          .on("end", (ev, d) => {
            if (!ev.active) sim.alphaTarget(0);
            d.fx = null;
            d.fy = null;
          }),
      );

    node.append("title").text((d) => `${d.id} · elo ${Math.round(d.elo)}`);

    const label = container
      .append("g")
      .selectAll("text")
      .data(nodes.filter((n) => n.elo > 1850))
      .join("text")
      .text((d) => d.id)
      .attr("font-size", 9)
      .attr("font-family", "var(--font-mono)")
      .attr("fill", "#8b98a9")
      .attr("pointer-events", "none");

    sim.on("tick", () => {
      link
        .attr("x1", (d) => (d.source as SimNode).x!)
        .attr("y1", (d) => (d.source as SimNode).y!)
        .attr("x2", (d) => (d.target as SimNode).x!)
        .attr("y2", (d) => (d.target as SimNode).y!);
      node.attr("cx", (d) => d.x!).attr("cy", (d) => d.y!);
      label.attr("x", (d) => d.x! + 7).attr("y", (d) => d.y! + 3);
    });

    return () => {
      sim.stop();
    };
  }, [filtered]);

  return (
    <div>
      <OfflineBanner show={offline} />
      <PageHeader
        title="International football as a graph"
        subtitle="Nodes are national teams (size = Elo), edges are recency- and importance-weighted match histories. Colors are graph communities found by modularity — they rediscover the continental confederations from topology alone."
      />
      <div className="grid grid-cols-1 lg:grid-cols-4 gap-4">
        <Panel className="lg:col-span-3 !p-2">
          <div className="flex gap-5 px-3 py-2 border-b border-line text-[12px] text-dim items-center">
            <label className="flex items-center gap-2">
              edge weight ≥ <span className="num text-ink">{minWeight.toFixed(1)}</span>
              <input
                type="range"
                min={0.5}
                max={10}
                step={0.5}
                value={minWeight}
                onChange={(e) => setMinWeight(+e.target.value)}
              />
            </label>
            <label className="flex items-center gap-2">
              elo ≥ <span className="num text-ink">{minElo}</span>
              <input
                type="range"
                min={1300}
                max={1900}
                step={25}
                value={minElo}
                onChange={(e) => setMinElo(+e.target.value)}
              />
            </label>
            <span className="text-faint">
              {filtered?.nodes.length ?? 0} teams · {filtered?.links.length ?? 0} edges · drag, zoom, click
            </span>
          </div>
          <svg ref={svgRef} className="w-full" style={{ height: 640 }} />
        </Panel>

        <Panel title={selected ? `gat attention — ${selected}` : "team inspector"}>
          {!selected && (
            <p className="text-[12px] text-faint">
              Click a node to see which teams the graph attention network attends to when forming its
              embedding — the learned “who tells you most about this team”.
            </p>
          )}
          {selected && (
            <div className="space-y-1.5">
              {(influence[selected] ?? []).map((inf) => (
                <div key={inf.team} className="flex items-center gap-2 text-[12px]">
                  <span className="w-28 truncate">{inf.team}</span>
                  <div className="flex-1 h-2.5 bg-panel2 rounded-sm overflow-hidden">
                    <div
                      className="h-full"
                      style={{
                        width: `${Math.min(100, inf.attention * 900)}%`,
                        background: "var(--color-accent2)",
                        opacity: 0.85,
                      }}
                    />
                  </div>
                  <span className="num text-faint w-12 text-right">{inf.attention.toFixed(3)}</span>
                </div>
              ))}
              {(influence[selected] ?? []).length === 0 && (
                <p className="text-[12px] text-faint">no attention data for this team</p>
              )}
            </div>
          )}
        </Panel>
      </div>
    </div>
  );
}
