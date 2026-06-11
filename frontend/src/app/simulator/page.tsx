"use client";

import { useEffect, useMemo, useState } from "react";
import { motion } from "framer-motion";
import { apiOffline, getJson, pct, postJson } from "@/lib/api";
import type { SimTeam, Simulation } from "@/lib/types";
import { OfflineBanner, PageHeader, Panel } from "@/components/ui";

const STAGE_COLS: { key: keyof SimTeam; label: string }[] = [
  { key: "r32", label: "R32" },
  { key: "r16", label: "R16" },
  { key: "qf", label: "QF" },
  { key: "sf", label: "SF" },
  { key: "final", label: "Final" },
  { key: "champion", label: "Champ" },
];

function heat(p: number): string {
  return `rgba(52, 211, 153, ${Math.min(0.92, p) * 0.9})`;
}

export default function Simulator() {
  const [sim, setSim] = useState<Simulation | null>(null);
  const [offline, setOffline] = useState(false);
  const [running, setRunning] = useState(false);

  useEffect(() => {
    getJson<Simulation>("/api/simulation/latest", "simulation_latest.json")
      .then((s) => {
        setSim(s);
        setOffline(apiOffline());
      })
      .catch(console.error);
  }, []);

  const byGroup = useMemo(() => {
    const m = new Map<string, SimTeam[]>();
    sim?.teams.forEach((t) => {
      m.set(t.group, [...(m.get(t.group) ?? []), t]);
    });
    m.forEach((v) => v.sort((a, b) => b.exp_points - a.exp_points));
    return m;
  }, [sim]);

  async function rerun() {
    setRunning(true);
    try {
      setSim(await postJson<Simulation>("/api/simulation/run", { n_sims: 5000, seed: Date.now() % 100000 }));
    } catch (e) {
      console.error(e);
    } finally {
      setRunning(false);
    }
  }

  if (!sim) return <div className="text-dim text-sm">loading…</div>;
  const top12 = sim.teams.slice(0, 12);

  return (
    <div>
      <OfflineBanner show={offline} />
      <PageHeader
        title="Tournament simulation"
        subtitle={`${sim.n_sims.toLocaleString()} simulated World Cups · official 12-group format with third-place allocation, extra-time and penalty modelling.`}
        right={
          <button
            onClick={rerun}
            disabled={running || offline}
            className="panel px-3 py-1.5 text-[12px] text-accent2 hover:border-line2 disabled:opacity-40"
          >
            {running ? "simulating…" : "re-simulate (5k, fresh seed)"}
          </button>
        }
      />

      <Panel title="advancement funnel — top 12" className="mb-4">
        <div className="overflow-x-auto">
          <table className="w-full text-[12px]">
            <thead>
              <tr className="text-left">
                <th className="microlabel font-normal py-1.5 pr-2">team</th>
                <th className="microlabel font-normal py-1.5 pr-2">grp</th>
                <th className="microlabel font-normal py-1.5 pr-3 text-right">xPts</th>
                {STAGE_COLS.map((s) => (
                  <th key={s.key} className="microlabel font-normal py-1.5 px-1 text-center">
                    {s.label}
                  </th>
                ))}
              </tr>
            </thead>
            <tbody>
              {top12.map((t, row) => (
                <tr key={t.team} className="border-t border-line">
                  <td className="py-1.5 pr-2 whitespace-nowrap">{t.team}</td>
                  <td className="num py-1.5 pr-2 text-faint">{t.group}</td>
                  <td className="num py-1.5 pr-3 text-right text-dim">{t.exp_points.toFixed(2)}</td>
                  {STAGE_COLS.map((s, col) => {
                    const p = t[s.key] as number;
                    return (
                      <td key={s.key} className="p-0.5">
                        <motion.div
                          initial={{ opacity: 0 }}
                          animate={{ opacity: 1 }}
                          transition={{ delay: 0.04 * row + 0.08 * col }}
                          className="num text-center py-1.5 rounded-sm"
                          style={{ background: heat(p), color: p > 0.55 ? "#06281c" : "var(--color-ink)" }}
                        >
                          {pct(p, p < 0.1 ? 1 : 0)}
                        </motion.div>
                      </td>
                    );
                  })}
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </Panel>

      <div className="grid grid-cols-1 md:grid-cols-2 xl:grid-cols-3 gap-4">
        {[...byGroup.entries()].map(([g, teams]) => (
          <Panel key={g} title={`group ${g}`}>
            <table className="w-full text-[12px]">
              <thead>
                <tr className="text-left">
                  <th className="microlabel font-normal pb-1">team</th>
                  <th className="microlabel font-normal pb-1 text-right">xPts</th>
                  <th className="microlabel font-normal pb-1 text-right">win grp</th>
                  <th className="microlabel font-normal pb-1 text-right">advance</th>
                </tr>
              </thead>
              <tbody>
                {teams.map((t) => (
                  <tr key={t.team} className="border-t border-line">
                    <td className="py-1.5">{t.team}</td>
                    <td className="num py-1.5 text-right text-dim">{t.exp_points.toFixed(1)}</td>
                    <td className="num py-1.5 text-right">{pct(t.group_positions[0])}</td>
                    <td className="num py-1.5 text-right text-accent">{pct(t.r32)}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </Panel>
        ))}
      </div>
    </div>
  );
}
