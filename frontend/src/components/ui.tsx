"use client";

import clsx from "clsx";
import { motion } from "framer-motion";

export function PageHeader({
  title,
  subtitle,
  right,
}: {
  title: string;
  subtitle?: string;
  right?: React.ReactNode;
}) {
  return (
    <div className="flex items-end justify-between mb-6">
      <div>
        <h1 className="text-xl font-semibold tracking-tight">{title}</h1>
        {subtitle && <p className="text-[13px] text-dim mt-1 max-w-2xl">{subtitle}</p>}
      </div>
      {right}
    </div>
  );
}

export function Panel({
  title,
  children,
  className,
  right,
}: {
  title?: string;
  children: React.ReactNode;
  className?: string;
  right?: React.ReactNode;
}) {
  return (
    <section className={clsx("panel p-4", className)}>
      {(title || right) && (
        <div className="flex items-center justify-between mb-3">
          {title && <h2 className="microlabel">{title}</h2>}
          {right}
        </div>
      )}
      {children}
    </section>
  );
}

export function Stat({ label, value, sub }: { label: string; value: string; sub?: string }) {
  return (
    <div className="panel px-4 py-3">
      <div className="microlabel">{label}</div>
      <div className="num text-lg mt-1">{value}</div>
      {sub && <div className="text-[11px] text-faint mt-0.5">{sub}</div>}
    </div>
  );
}

/** Animated three-way W/D/L probability bar. */
export function ProbBar({
  probs,
  labels,
  height = 30,
}: {
  probs: number[];
  labels?: [string, string, string];
  height?: number;
}) {
  const colors = ["var(--color-accent)", "var(--color-draw)", "var(--color-loss)"];
  return (
    <div>
      <div
        className="flex w-full overflow-hidden rounded border border-line"
        style={{ height }}
      >
        {probs.map((p, i) => (
          <motion.div
            key={i}
            initial={{ width: 0 }}
            animate={{ width: `${100 * p}%` }}
            transition={{ duration: 0.6, ease: "easeOut" }}
            style={{ background: colors[i], opacity: 0.85 }}
            className="h-full"
          />
        ))}
      </div>
      {labels && (
        <div className="flex justify-between mt-1.5">
          {labels.map((l, i) => (
            <span key={l} className="text-[11px] text-dim">
              {l} <span className="num text-ink">{(100 * probs[i]).toFixed(1)}%</span>
            </span>
          ))}
        </div>
      )}
    </div>
  );
}

export function OfflineBanner({ show }: { show: boolean }) {
  if (!show) return null;
  return (
    <div className="mb-4 rounded border border-gold/40 bg-gold/10 px-3 py-2 text-[12px] text-gold">
      Live API unreachable — showing the bundled artifact snapshot. Interactive prediction and
      re-simulation need the backend (<span className="num">make api</span>).
    </div>
  );
}

export const COMMUNITY_COLORS = [
  "#34d399",
  "#22d3ee",
  "#fbbf24",
  "#fb7185",
  "#a78bfa",
  "#f97316",
  "#84cc16",
  "#e879f9",
  "#38bdf8",
  "#facc15",
];
