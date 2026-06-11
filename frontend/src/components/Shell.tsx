"use client";

import Link from "next/link";
import { usePathname } from "next/navigation";
import clsx from "clsx";

const NAV = [
  { href: "/", label: "Overview", code: "OVR" },
  { href: "/simulator", label: "Tournament Sim", code: "SIM" },
  { href: "/predict", label: "Match Predictor", code: "PRD" },
  { href: "/network", label: "Team Network", code: "NET" },
  { href: "/embeddings", label: "Embeddings", code: "EMB" },
  { href: "/bayesian", label: "Bayesian Lab", code: "BAY" },
  { href: "/models", label: "Model Bench", code: "MDL" },
];

export function Shell({ children }: { children: React.ReactNode }) {
  const pathname = usePathname();
  return (
    <div className="flex min-h-screen">
      <aside className="fixed inset-y-0 left-0 w-52 border-r border-line bg-panel flex flex-col">
        <Link href="/" className="px-5 py-5 border-b border-line block">
          <div className="text-sm font-semibold tracking-tight">
            WC26<span className="text-accent">·</span>INTEL
          </div>
          <div className="microlabel mt-1">prediction platform</div>
        </Link>
        <nav className="flex-1 py-3">
          {NAV.map((item) => {
            const active = pathname === item.href;
            return (
              <Link
                key={item.href}
                href={item.href}
                className={clsx(
                  "flex items-center justify-between px-5 py-2.5 text-[13px] transition-colors",
                  active
                    ? "text-accent bg-panel2 border-r-2 border-accent"
                    : "text-dim hover:text-ink hover:bg-panel2",
                )}
              >
                <span>{item.label}</span>
                <span className="num text-[10px] text-faint">{item.code}</span>
              </Link>
            );
          })}
        </nav>
        <div className="px-5 py-4 border-t border-line">
          <div className="microlabel">data through</div>
          <div className="num text-xs text-dim mt-1">2026-06-10</div>
          <div className="microlabel mt-3">stack</div>
          <div className="text-[11px] text-faint mt-1 leading-relaxed">
            XGB · LGBM · CatBoost
            <br />
            Bayesian Poisson · GNN
            <br />
            Monte Carlo ×20k
          </div>
        </div>
      </aside>
      <main className="ml-52 flex-1 min-w-0 px-8 py-7">{children}</main>
    </div>
  );
}
