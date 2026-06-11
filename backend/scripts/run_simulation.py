"""Stage 3 pipeline: Monte Carlo simulation of the 2026 World Cup.

Usage: python scripts/run_simulation.py [--sims 10000] [--posterior-draws 8]
"""

from __future__ import annotations

import argparse
import json
import logging
import time

import joblib

from worldcup import config
from worldcup.logging_conf import setup_logging
from worldcup.simulation.engine import TournamentSimulator

log = logging.getLogger("run_simulation")


def main(n_sims: int, posterior_draws: int) -> None:
    t0 = time.time()
    bundle = joblib.load(config.ARTIFACTS_DIR / "model_bundle.joblib")
    cfg = json.loads((config.CONFIGS_DIR / "worldcup_2026.json").read_text())
    sim = TournamentSimulator(bundle, cfg)
    log.info("outcome matrices ready (%.1fs); simulating %d tournaments...", time.time() - t0, n_sims)

    if posterior_draws > 0:
        result = sim.run_with_posterior_uncertainty(n_sims=n_sims, posterior_draws=posterior_draws)
    else:
        result = sim.run(n_sims=n_sims)

    out = config.ARTIFACTS_DIR / "simulation_latest.json"
    out.write_text(json.dumps(result, indent=2))
    log.info("wrote %s in %.1f min", out, (time.time() - t0) / 60)

    log.info("championship odds:")
    for t in result["teams"][:12]:
        log.info(
            "  %-15s champion %5.1f%%  (mc ci %4.1f-%4.1f%%, param sd %.1fpp)  final %5.1f%%  group win %5.1f%%",
            t["team"],
            100 * t["champion"],
            100 * t["champion_ci95"][0],
            100 * t["champion_ci95"][1],
            100 * t.get("champion_param_sd", 0),
            100 * t["final"],
            100 * t["group_positions"][0],
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--sims", type=int, default=10_000)
    parser.add_argument("--posterior-draws", type=int, default=8)
    args = parser.parse_args()
    setup_logging()
    main(args.sims, args.posterior_draws)
