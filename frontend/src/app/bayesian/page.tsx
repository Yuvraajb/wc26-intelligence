"use client";

import { useEffect, useMemo, useState } from "react";
import {
  CartesianGrid,
  ErrorBar,
  Line,
  LineChart,
  ResponsiveContainer,
  Scatter,
  ScatterChart,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";
import { apiOffline, getJson, pct } from "@/lib/api";
import type { BayesianPosterior, PosteriorStep } from "@/lib/types";
import { OfflineBanner, PageHeader, Panel } from "@/components/ui";

const AXIS = { stroke: "#5b6878", fontSize: 10, fontFamily: "var(--font-mono)" };
const TOOLTIP_STYLE = {
  backgroundColor: "#0d1117",
  border: "1px solid #2a3441",
  borderRadius: 6,
  fontSize: 12,
};

export default function BayesianLab() {
  const [updates, setUpdates] = useState<Record<string, PosteriorStep[]>>({});
  const [posteriors, setPosteriors] = useState<BayesianPosterior[]>([]);
  const [team, setTeam] = useState<string>("");
  const [offline, setOffline] = useState(false);

  useEffect(() => {
    Promise.all([
      getJson<Record<string, PosteriorStep[]>>("/api/bayesian/updates", "bayesian_updates.json"),
      getJson<BayesianPosterior[]>("/api/bayesian/posteriors", "bayesian_posteriors.json"),
    ])
      .then(([u, p]) => {
        setUpdates(u);
        setPosteriors(p);
        setTeam(Object.keys(u)[0] ?? "");
        setOffline(apiOffline());
      })
      .catch(console.error);
  }, []);

  const steps = useMemo(
    () =>
      (updates[team] ?? []).map((s, i) => ({
        ...s,
        idx: i + 1,
        attack_lo: s.attack - 1.96 * s.attack_sd,
        attack_hi: s.attack + 1.96 * s.attack_sd,
        band: [s.attack - 1.96 * s.attack_sd, s.attack + 1.96 * s.attack_sd],
        err: 1.96 * s.attack_sd,
      })),
    [updates, team],
  );

  const scatter = useMemo(
    () =>
      posteriors.slice(0, 40).map((p) => ({
        ...p,
        attack_err: 1.96 * p.attack_sd,
        defense_err: 1.96 * p.defense_sd,
      })),
    [posteriors],
  );

  return (
    <div>
      <OfflineBanner show={offline} />
      <PageHeader
        title="Bayesian laboratory"
        subtitle="A Poisson attack/defense model with Laplace-approximated posteriors. Watch beliefs update match by match — the credible interval tightens (or shifts) as evidence arrives."
        right={
          <div className="flex gap-1">
            {Object.keys(updates).map((t) => (
              <button
                key={t}
                onClick={() => setTeam(t)}
                className={`panel px-3 py-1.5 text-[12px] ${
                  team === t ? "text-accent border-accent/50" : "text-dim hover:text-ink"
                }`}
              >
                {t}
              </button>
            ))}
          </div>
        }
      />

      <div className="grid grid-cols-1 lg:grid-cols-2 gap-4 mb-4">
        <Panel title={`posterior attack rating — ${team} (±95% credible interval)`}>
          <ResponsiveContainer width="100%" height={280}>
            <LineChart data={steps} margin={{ top: 8, right: 12, bottom: 4, left: -18 }}>
              <CartesianGrid stroke="#1c232e" strokeDasharray="2 4" />
              <XAxis dataKey="date" tick={AXIS} tickLine={false} />
              <YAxis tick={AXIS} tickLine={false} domain={["auto", "auto"]} />
              <Tooltip
                contentStyle={TOOLTIP_STYLE}
                formatter={(v) => (typeof v === "number" ? v.toFixed(3) : String(v))}
              />
              <Line
                dataKey="attack"
                stroke="#34d399"
                strokeWidth={2}
                dot={{ r: 3, fill: "#34d399" }}
                isAnimationActive
              >
                <ErrorBar dataKey="err" stroke="#34d39966" width={5} />
              </Line>
            </LineChart>
          </ResponsiveContainer>
        </Panel>

        <Panel title={`match-by-match — prior win prob vs result`}>
          <table className="w-full text-[12px]">
            <thead>
              <tr className="text-left">
                <th className="microlabel font-normal pb-1.5">date</th>
                <th className="microlabel font-normal pb-1.5">opponent</th>
                <th className="microlabel font-normal pb-1.5 text-right">p(win) before</th>
                <th className="microlabel font-normal pb-1.5 text-right">result</th>
                <th className="microlabel font-normal pb-1.5 text-right">attack ±sd</th>
              </tr>
            </thead>
            <tbody>
              {steps.map((s) => (
                <tr key={s.date + s.opponent} className="border-t border-line">
                  <td className="num py-1.5 text-faint">{s.date}</td>
                  <td className="py-1.5">{s.opponent}</td>
                  <td className="num py-1.5 text-right">{pct(s.predicted_win_prob)}</td>
                  <td
                    className="num py-1.5 text-right"
                    style={{
                      color:
                        s.actual === "win"
                          ? "var(--color-accent)"
                          : s.actual === "loss"
                            ? "var(--color-loss)"
                            : "var(--color-draw)",
                    }}
                  >
                    {s.score} {s.actual}
                  </td>
                  <td className="num py-1.5 text-right text-dim">
                    {s.attack.toFixed(2)} ± {s.attack_sd.toFixed(2)}
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </Panel>
      </div>

      <Panel title="posterior attack vs defense — top 40 (error bars: 95% credible)">
        <ResponsiveContainer width="100%" height={420}>
          <ScatterChart margin={{ top: 10, right: 20, bottom: 10, left: -10 }}>
            <CartesianGrid stroke="#1c232e" strokeDasharray="2 4" />
            <XAxis
              dataKey="attack"
              name="attack"
              tick={AXIS}
              tickLine={false}
              type="number"
              domain={["auto", "auto"]}
              label={{ value: "attack →", fill: "#5b6878", fontSize: 11, position: "insideBottom", offset: -4 }}
            />
            <YAxis
              dataKey="defense"
              name="defense"
              tick={AXIS}
              tickLine={false}
              type="number"
              domain={["auto", "auto"]}
              label={{ value: "defense →", fill: "#5b6878", fontSize: 11, angle: -90, position: "insideLeft" }}
            />
            <Tooltip
              contentStyle={TOOLTIP_STYLE}
              formatter={(v) => (typeof v === "number" ? v.toFixed(3) : String(v))}
              labelFormatter={() => ""}
              content={({ payload }) => {
                const p = payload?.[0]?.payload as BayesianPosterior | undefined;
                if (!p) return null;
                return (
                  <div style={TOOLTIP_STYLE} className="px-2.5 py-1.5">
                    <div className="font-medium">{p.team}</div>
                    <div className="num text-dim">
                      atk {p.attack.toFixed(2)}±{p.attack_sd.toFixed(2)} · def {p.defense.toFixed(2)}±
                      {p.defense_sd.toFixed(2)}
                    </div>
                  </div>
                );
              }}
            />
            <Scatter data={scatter} fill="#22d3ee" fillOpacity={0.8}>
              <ErrorBar dataKey="attack_err" direction="x" stroke="#22d3ee44" width={3} />
              <ErrorBar dataKey="defense_err" direction="y" stroke="#22d3ee44" width={3} />
            </Scatter>
          </ScatterChart>
        </ResponsiveContainer>
      </Panel>
    </div>
  );
}
