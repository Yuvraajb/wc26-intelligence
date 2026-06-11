"use client";

import { useEffect, useMemo, useState } from "react";
import { motion } from "framer-motion";
import { apiOffline, getJson, pct, postJson } from "@/lib/api";
import type { Prediction, TeamRanking } from "@/lib/types";
import { OfflineBanner, PageHeader, Panel, ProbBar } from "@/components/ui";

const MODEL_LABELS: Record<string, string> = {
  xgb: "XGBoost",
  lgbm: "LightGBM",
  catboost: "CatBoost",
  bayesian: "Bayesian Poisson",
  gnn: "Graph NN",
};

export default function Predict() {
  const [teams, setTeams] = useState<TeamRanking[]>([]);
  const [home, setHome] = useState("Argentina");
  const [away, setAway] = useState("France");
  const [neutral, setNeutral] = useState(true);
  const [pred, setPred] = useState<Prediction | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [loading, setLoading] = useState(false);
  const [offline, setOffline] = useState(false);

  useEffect(() => {
    getJson<{ teams: TeamRanking[] }>("/api/teams?limit=250", "teams.json")
      .then((d) => {
        setTeams(d.teams);
        setOffline(apiOffline());
      })
      .catch(console.error);
  }, []);

  async function run() {
    setLoading(true);
    setError(null);
    try {
      setPred(
        await postJson<Prediction>("/api/predict", {
          home_team: home,
          away_team: away,
          neutral,
          importance: "world_cup",
        }),
      );
    } catch (e) {
      setError(e instanceof Error ? e.message : "prediction failed");
    } finally {
      setLoading(false);
    }
  }

  const topShap = useMemo(
    () => (pred ? [...pred.shap].sort((a, b) => Math.abs(b.shap.home_win) - Math.abs(a.shap.home_win)).slice(0, 10) : []),
    [pred],
  );
  const maxShap = Math.max(...topShap.map((c) => Math.abs(c.shap.home_win)), 1e-9);
  const maxGrid = pred ? Math.max(...pred.score_grid.flat()) : 1;

  const select = (value: string, set: (v: string) => void) => (
    <select
      value={value}
      onChange={(e) => set(e.target.value)}
      className="panel px-3 py-2 text-[13px] bg-panel2 outline-none min-w-44"
    >
      {teams.map((t) => (
        <option key={t.team} value={t.team}>
          {t.team} ({Math.round(t.elo)})
        </option>
      ))}
    </select>
  );

  return (
    <div>
      <OfflineBanner show={offline} />
      <PageHeader
        title="Match predictor"
        subtitle="Five models vote; a stacking meta-learner combines them. Bayesian credible intervals quantify how sure the system is allowed to be."
      />

      <Panel className="mb-4">
        <div className="flex flex-wrap items-center gap-3">
          {select(home, setHome)}
          <span className="microlabel">vs</span>
          {select(away, setAway)}
          <label className="flex items-center gap-2 text-[12px] text-dim cursor-pointer">
            <input type="checkbox" checked={neutral} onChange={(e) => setNeutral(e.target.checked)} />
            neutral venue
          </label>
          <button
            onClick={run}
            disabled={loading || offline || home === away}
            className="panel px-4 py-2 text-[13px] text-accent hover:border-line2 disabled:opacity-40"
          >
            {loading ? "computing…" : "predict"}
          </button>
          {offline && <span className="text-[12px] text-gold">requires live API</span>}
          {error && <span className="text-[12px] text-loss">{error}</span>}
        </div>
      </Panel>

      {pred && (
        <motion.div initial={{ opacity: 0, y: 8 }} animate={{ opacity: 1, y: 0 }} className="space-y-4">
          <Panel title="ensemble verdict">
            <ProbBar
              probs={pred.ensemble}
              labels={[`${pred.home_team} win`, "draw", `${pred.away_team} win`]}
              height={36}
            />
            <div className="num text-[12px] text-dim mt-3">
              expected goals {pred.bayesian_ci.expected_goals[0].toFixed(2)} —{" "}
              {pred.bayesian_ci.expected_goals[1].toFixed(2)}
            </div>
          </Panel>

          <div className="grid grid-cols-1 lg:grid-cols-2 gap-4">
            <Panel title="model committee · with 95% bayesian credible interval">
              <table className="w-full text-[12px]">
                <thead>
                  <tr className="text-left">
                    <th className="microlabel font-normal pb-2">model</th>
                    <th className="microlabel font-normal pb-2 text-right">home</th>
                    <th className="microlabel font-normal pb-2 text-right">draw</th>
                    <th className="microlabel font-normal pb-2 text-right">away</th>
                  </tr>
                </thead>
                <tbody>
                  {Object.entries(pred.per_model).map(([name, p]) => (
                    <tr key={name} className="border-t border-line">
                      <td className="py-1.5">{MODEL_LABELS[name] ?? name}</td>
                      {p.map((v, i) => (
                        <td key={i} className="num py-1.5 text-right text-dim">
                          {pct(v)}
                        </td>
                      ))}
                    </tr>
                  ))}
                  <tr className="border-t border-line2 text-accent">
                    <td className="py-1.5 font-medium">Ensemble</td>
                    {pred.ensemble.map((v, i) => (
                      <td key={i} className="num py-1.5 text-right">
                        {pct(v)}
                      </td>
                    ))}
                  </tr>
                  <tr className="text-faint">
                    <td className="py-1.5">Bayesian 95% CI</td>
                    {pred.bayesian_ci.ci_low.map((lo, i) => (
                      <td key={i} className="num py-1.5 text-right">
                        {pct(lo, 0)}–{pct(pred.bayesian_ci.ci_high[i], 0)}
                      </td>
                    ))}
                  </tr>
                </tbody>
              </table>
            </Panel>

            <Panel title="scoreline heatmap · bayesian poisson + dixon-coles">
              <div className="grid grid-cols-8 gap-0.5 text-[10px]">
                <div />
                {pred.score_grid[0].map((_, j) => (
                  <div key={j} className="num text-center text-faint">
                    {j}
                  </div>
                ))}
                {pred.score_grid.map((row, i) => (
                  <>
                    <div key={`l${i}`} className="num text-faint flex items-center justify-center">
                      {i}
                    </div>
                    {row.map((p, j) => (
                      <div
                        key={`${i}-${j}`}
                        className="num aspect-square flex items-center justify-center rounded-[2px]"
                        style={{
                          background: `rgba(34, 211, 238, ${(0.95 * p) / maxGrid})`,
                          color: p / maxGrid > 0.5 ? "#04222a" : "var(--color-dim)",
                        }}
                        title={`${pred.home_team} ${i} – ${j} ${pred.away_team}: ${pct(p)}`}
                      >
                        {p > 0.005 ? (100 * p).toFixed(0) : ""}
                      </div>
                    ))}
                  </>
                ))}
              </div>
              <div className="text-[11px] text-faint mt-2">
                rows: {pred.home_team} goals · cols: {pred.away_team} goals · cells: % of sims
              </div>
            </Panel>
          </div>

          <Panel title="why — shap attribution (xgboost component, home-win logit)">
            <div className="space-y-1.5">
              {topShap.map((c) => {
                const v = c.shap.home_win;
                return (
                  <div key={c.feature} className="flex items-center gap-2 text-[12px]">
                    <span className="w-44 truncate text-dim">{c.feature}</span>
                    <span className="num w-16 text-right text-faint">{c.value.toFixed(2)}</span>
                    <div className="flex-1 flex items-center h-4">
                      <div className="w-1/2 flex justify-end">
                        {v < 0 && (
                          <motion.div
                            initial={{ width: 0 }}
                            animate={{ width: `${(100 * Math.abs(v)) / maxShap}%` }}
                            className="h-3 rounded-l-sm"
                            style={{ background: "var(--color-loss)", opacity: 0.8 }}
                          />
                        )}
                      </div>
                      <div className="w-px h-4 bg-line2" />
                      <div className="w-1/2">
                        {v > 0 && (
                          <motion.div
                            initial={{ width: 0 }}
                            animate={{ width: `${(100 * v) / maxShap}%` }}
                            className="h-3 rounded-r-sm"
                            style={{ background: "var(--color-accent)", opacity: 0.8 }}
                          />
                        )}
                      </div>
                    </div>
                    <span className="num w-14 text-right" style={{ color: v >= 0 ? "var(--color-accent)" : "var(--color-loss)" }}>
                      {v >= 0 ? "+" : ""}
                      {v.toFixed(3)}
                    </span>
                  </div>
                );
              })}
            </div>
          </Panel>
        </motion.div>
      )}
    </div>
  );
}
