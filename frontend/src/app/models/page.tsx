"use client";

import { useEffect, useMemo, useState } from "react";
import {
  CartesianGrid,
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
import type { CalibrationArtifact, MetricsArtifact, ShapArtifact } from "@/lib/types";
import { OfflineBanner, PageHeader, Panel } from "@/components/ui";

const AXIS = { stroke: "#5b6878", fontSize: 10, fontFamily: "var(--font-mono)" };
const TOOLTIP_STYLE = {
  backgroundColor: "#0d1117",
  border: "1px solid #2a3441",
  borderRadius: 6,
  fontSize: 12,
};
const MODEL_ORDER = [
  "elo",
  "logreg",
  "rf",
  "xgb",
  "lgbm",
  "catboost",
  "bayesian",
  "gnn_gcn",
  "gnn_sage",
  "gnn_gat",
  "ensemble",
];
const CAL_COLORS: Record<string, string> = {
  elo: "#5b6878",
  xgb: "#fbbf24",
  bayesian: "#22d3ee",
  ensemble: "#34d399",
};

export default function Models() {
  const [metrics, setMetrics] = useState<MetricsArtifact | null>(null);
  const [calibration, setCalibration] = useState<CalibrationArtifact | null>(null);
  const [shap, setShap] = useState<ShapArtifact | null>(null);
  const [depFeature, setDepFeature] = useState<string>("");
  const [impTeam, setImpTeam] = useState<string>("__global__");
  const [offline, setOffline] = useState(false);

  useEffect(() => {
    Promise.all([
      getJson<MetricsArtifact>("/api/models/metrics", "metrics.json"),
      getJson<CalibrationArtifact>("/api/models/calibration", "calibration.json"),
      getJson<ShapArtifact>("/api/shap/global", "shap_summary.json"),
    ])
      .then(([m, c, s]) => {
        setMetrics(m);
        setCalibration(c);
        setShap(s);
        setDepFeature(Object.keys(s.dependence)[0] ?? "");
        setOffline(apiOffline());
      })
      .catch(console.error);
  }, []);

  const globalImportance = useMemo(() => {
    if (!shap) return [];
    if (impTeam !== "__global__" && shap.team_importance[impTeam]) {
      return shap.team_importance[impTeam].map((r) => ({ feature: r.feature, value: r.importance }));
    }
    return shap.features
      .map((f, i) => ({ feature: f, value: shap.overall[i] }))
      .sort((a, b) => b.value - a.value)
      .slice(0, 12);
  }, [shap, impTeam]);

  const depData = useMemo(() => {
    if (!shap || !depFeature || !shap.dependence[depFeature]) return [];
    const d = shap.dependence[depFeature];
    return d.values.map((v, i) => ({ x: v, y: d.shap_home_win[i] }));
  }, [shap, depFeature]);

  if (!metrics || !calibration || !shap) return <div className="text-dim text-sm">loading…</div>;

  const best = Object.fromEntries(
    (["accuracy", "log_loss", "brier", "ece"] as const).map((k) => [
      k,
      Object.values(metrics.models).reduce(
        (acc, m) => (k === "accuracy" ? Math.max(acc, m[k]) : Math.min(acc, m[k])),
        k === "accuracy" ? 0 : Infinity,
      ),
    ]),
  );
  const maxImp = Math.max(...globalImportance.map((g) => g.value), 1e-9);

  return (
    <div>
      <OfflineBanner show={offline} />
      <PageHeader
        title="Model bench"
        subtitle={`Every model scored on the same untouched temporal holdout (${metrics.splits.test_start} → ${metrics.splits.data_through}, ${metrics.splits.test_rows.toLocaleString()} internationals). Proper scoring rules only.`}
      />

      <div className="grid grid-cols-1 lg:grid-cols-3 gap-4 mb-4">
        <Panel title="holdout leaderboard" className="lg:col-span-2">
          <table className="w-full text-[12px]">
            <thead>
              <tr className="text-left">
                <th className="microlabel font-normal pb-2">model</th>
                <th className="microlabel font-normal pb-2 text-right">accuracy</th>
                <th className="microlabel font-normal pb-2 text-right">log loss ↓</th>
                <th className="microlabel font-normal pb-2 text-right">brier ↓</th>
                <th className="microlabel font-normal pb-2 text-right">ece ↓</th>
              </tr>
            </thead>
            <tbody>
              {MODEL_ORDER.filter((k) => metrics.models[k]).map((name) => {
                const m = metrics.models[name];
                const cell = (v: number, k: keyof typeof best, fmt: (x: number) => string) => (
                  <td
                    className="num py-1.5 text-right"
                    style={{ color: v === best[k] ? "var(--color-accent)" : "var(--color-dim)" }}
                  >
                    {fmt(v)}
                  </td>
                );
                return (
                  <tr key={name} className={`border-t border-line ${name === "ensemble" ? "bg-panel2" : ""}`}>
                    <td className="py-1.5">{name === "ensemble" ? "stacking ensemble ★" : name}</td>
                    {cell(m.accuracy, "accuracy", (x) => pct(x, 2))}
                    {cell(m.log_loss, "log_loss", (x) => x.toFixed(4))}
                    {cell(m.brier, "brier", (x) => x.toFixed(4))}
                    {cell(m.ece, "ece", (x) => x.toFixed(4))}
                  </tr>
                );
              })}
            </tbody>
          </table>
        </Panel>

        <Panel title="who does the meta-model trust?">
          <div className="space-y-2 mt-1">
            {Object.entries(metrics.stacking_weights)
              .sort(([, a], [, b]) => b - a)
              .map(([name, w]) => (
                <div key={name} className="flex items-center gap-2 text-[12px]">
                  <span className="w-20">{name}</span>
                  <div className="flex-1 h-3 bg-panel2 rounded-sm overflow-hidden">
                    <div
                      className="h-full"
                      style={{ width: `${300 * w}%`, background: "var(--color-accent2)", opacity: 0.85 }}
                    />
                  </div>
                  <span className="num text-dim w-12 text-right">{pct(w)}</span>
                </div>
              ))}
          </div>
          <p className="text-[11px] text-faint mt-3 leading-relaxed">
            Normalized |coefficients| of the stacking logistic regression. The Bayesian and graph
            models earn weight by being <em>decorrelated</em> from the tree ensembles, not by raw
            accuracy. Best GNN by validation: {metrics.best_gnn_arch.toUpperCase()}.
          </p>
        </Panel>
      </div>

      <div className="grid grid-cols-1 lg:grid-cols-2 gap-4 mb-4">
        <Panel title="reliability — p(home win) predicted vs observed">
          <ResponsiveContainer width="100%" height={300}>
            <LineChart margin={{ top: 8, right: 12, bottom: 4, left: -18 }}>
              <CartesianGrid stroke="#1c232e" strokeDasharray="2 4" />
              <XAxis
                dataKey="predicted"
                type="number"
                domain={[0, 1]}
                tick={AXIS}
                tickLine={false}
              />
              <YAxis type="number" domain={[0, 1]} tick={AXIS} tickLine={false} />
              <Tooltip
                contentStyle={TOOLTIP_STYLE}
                formatter={(v) => (typeof v === "number" ? v.toFixed(3) : String(v))}
              />
              <Line
                data={[{ predicted: 0, observed: 0 }, { predicted: 1, observed: 1 }]}
                dataKey="observed"
                stroke="#2a3441"
                strokeDasharray="4 4"
                dot={false}
                isAnimationActive={false}
              />
              {Object.entries(CAL_COLORS).map(([name, color]) =>
                calibration[name] ? (
                  <Line
                    key={name}
                    data={calibration[name].home_win}
                    dataKey="observed"
                    name={name}
                    stroke={color}
                    strokeWidth={1.8}
                    dot={{ r: 2.5, fill: color }}
                  />
                ) : null,
              )}
            </LineChart>
          </ResponsiveContainer>
          <div className="flex gap-4 mt-1">
            {Object.entries(CAL_COLORS).map(([name, color]) => (
              <span key={name} className="text-[11px]" style={{ color }}>
                ● {name}
              </span>
            ))}
          </div>
        </Panel>

        <Panel
          title="shap dependence — effect on home-win logit"
          right={
            <select
              value={depFeature}
              onChange={(e) => setDepFeature(e.target.value)}
              className="bg-panel2 border border-line rounded px-2 py-1 text-[11px] outline-none"
            >
              {Object.keys(shap.dependence).map((f) => (
                <option key={f}>{f}</option>
              ))}
            </select>
          }
        >
          <ResponsiveContainer width="100%" height={300}>
            <ScatterChart margin={{ top: 8, right: 12, bottom: 4, left: -14 }}>
              <CartesianGrid stroke="#1c232e" strokeDasharray="2 4" />
              <XAxis dataKey="x" type="number" tick={AXIS} tickLine={false} domain={["auto", "auto"]} />
              <YAxis dataKey="y" type="number" tick={AXIS} tickLine={false} domain={["auto", "auto"]} />
              <Tooltip
                contentStyle={TOOLTIP_STYLE}
                formatter={(v) => (typeof v === "number" ? v.toFixed(3) : String(v))}
              />
              <Scatter data={depData} fill="#fbbf24" fillOpacity={0.55} isAnimationActive={false} />
            </ScatterChart>
          </ResponsiveContainer>
        </Panel>
      </div>

      <Panel
        title="feature importance — mean |shap|"
        right={
          <select
            value={impTeam}
            onChange={(e) => setImpTeam(e.target.value)}
            className="bg-panel2 border border-line rounded px-2 py-1 text-[11px] outline-none"
          >
            <option value="__global__">global</option>
            {Object.keys(shap.team_importance)
              .sort()
              .map((t) => (
                <option key={t} value={t}>
                  {t} (home games)
                </option>
              ))}
          </select>
        }
      >
        <div className="space-y-1.5">
          {globalImportance.map((g) => (
            <div key={g.feature} className="flex items-center gap-2 text-[12px]">
              <span className="w-44 truncate text-dim">{g.feature}</span>
              <div className="flex-1 h-3 bg-panel2 rounded-sm overflow-hidden">
                <div
                  className="h-full"
                  style={{ width: `${(100 * g.value) / maxImp}%`, background: "var(--color-gold)", opacity: 0.8 }}
                />
              </div>
              <span className="num text-faint w-14 text-right">{g.value.toFixed(3)}</span>
            </div>
          ))}
        </div>
      </Panel>
    </div>
  );
}
