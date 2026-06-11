"use client";

import { useEffect, useState } from "react";
import Link from "next/link";
import { motion } from "framer-motion";
import { getJson, pct, apiOffline } from "@/lib/api";
import type { MetricsArtifact, Simulation } from "@/lib/types";
import { OfflineBanner, PageHeader, Panel, Stat } from "@/components/ui";

export default function Overview() {
  const [sim, setSim] = useState<Simulation | null>(null);
  const [metrics, setMetrics] = useState<MetricsArtifact | null>(null);
  const [offline, setOffline] = useState(false);

  useEffect(() => {
    (async () => {
      const s = await getJson<Simulation>("/api/simulation/latest", "simulation_latest.json");
      const m = await getJson<MetricsArtifact>("/api/models/metrics", "metrics.json");
      setSim(s);
      setMetrics(m);
      setOffline(apiOffline());
    })().catch(console.error);
  }, []);

  if (!sim || !metrics) return <div className="text-dim text-sm">loading…</div>;

  const top = sim.teams.slice(0, 10);
  const maxP = top[0].champion;
  const ens = metrics.models.ensemble;

  return (
    <div>
      <OfflineBanner show={offline} />
      <PageHeader
        title="FIFA World Cup 2026 — win probabilities"
        subtitle={`${sim.n_sims.toLocaleString()} Monte Carlo tournaments over the official bracket, driven by a stacked ensemble of gradient boosting, Bayesian Poisson, and graph neural network models.`}
      />

      <div className="grid grid-cols-2 md:grid-cols-5 gap-3 mb-6">
        <Stat label="train matches" value={metrics.splits.train_rows.toLocaleString()} sub={`through ${metrics.splits.test_start}`} />
        <Stat label="holdout matches" value={metrics.splits.test_rows.toLocaleString()} sub="2023 → today, untouched" />
        <Stat label="ensemble log loss" value={ens.log_loss.toFixed(4)} sub={`accuracy ${pct(ens.accuracy)}`} />
        <Stat label="simulations" value={sim.n_sims.toLocaleString()} sub={`+${sim.posterior_draws ?? 0} posterior draws`} />
        <Stat label="data through" value={metrics.splits.data_through} sub="all internationals since 1920" />
      </div>

      <div className="grid grid-cols-1 lg:grid-cols-3 gap-4">
        <Panel title="championship odds — top 10" className="lg:col-span-2">
          <div className="space-y-2">
            {top.map((t, i) => (
              <div key={t.team} className="flex items-center gap-3">
                <span className="num text-[11px] text-faint w-5">{i + 1}</span>
                <span className="text-[13px] w-32 truncate">{t.team}</span>
                <div className="flex-1 h-5 relative rounded-sm overflow-hidden bg-panel2 border border-line">
                  <motion.div
                    initial={{ width: 0 }}
                    animate={{ width: `${(100 * t.champion) / maxP}%` }}
                    transition={{ duration: 0.7, delay: i * 0.05 }}
                    className="h-full"
                    style={{ background: i === 0 ? "var(--color-gold)" : "var(--color-accent)", opacity: 0.8 }}
                  />
                  {/* 95% Monte Carlo CI whisker */}
                  <div
                    className="absolute top-1/2 -translate-y-1/2 h-[2px] bg-ink/70"
                    style={{
                      left: `${(100 * t.champion_ci95[0]) / maxP}%`,
                      width: `${(100 * (t.champion_ci95[1] - t.champion_ci95[0])) / maxP}%`,
                    }}
                  />
                </div>
                <span className="num text-[13px] w-14 text-right">{pct(t.champion)}</span>
                <span className="num text-[10px] text-faint w-20 text-right">
                  ±{(100 * (t.champion_param_sd ?? 0)).toFixed(1)}pp param
                </span>
              </div>
            ))}
          </div>
          <p className="text-[11px] text-faint mt-3">
            Whiskers: 95% Monte Carlo CI. “param”: standard deviation under Bayesian posterior
            re-draws of team strengths (epistemic uncertainty).
          </p>
        </Panel>

        <Panel title="most likely finals">
          <div className="space-y-2.5">
            {sim.finals.slice(0, 8).map((f) => (
              <div key={f.teams.join()} className="flex items-center justify-between text-[13px]">
                <span className="truncate">
                  {f.teams[0]} <span className="text-faint">vs</span> {f.teams[1]}
                </span>
                <span className="num text-dim">{pct(f.prob)}</span>
              </div>
            ))}
          </div>
          <div className="mt-5 pt-4 border-t border-line space-y-2">
            {[
              { href: "/simulator", label: "Full tournament simulation →" },
              { href: "/predict", label: "Predict any matchup →" },
              { href: "/network", label: "Football as a graph →" },
            ].map((l) => (
              <Link key={l.href} href={l.href} className="block text-[13px] text-accent2 hover:underline">
                {l.label}
              </Link>
            ))}
          </div>
        </Panel>
      </div>
    </div>
  );
}
