"""
15_router_comparison.py — Offline static-threshold vs bandit router comparison.

Addresses the question: "Does the bandit beat a trivial static selectivity
threshold, and does the answer change with reward calibration (L_MAX)?"

Method (offline replay):
    1. Load per-query outcomes for BOTH arms (pre_filter, post_filter) from
       baselines_results.json.  These are deterministic so they serve as the
       oracle outcome for any routing policy.
    2. Load the bandit's per-query routing decisions from bandit_results.json
       to reconstruct what the trained bandit actually chose per query.
    3. For each candidate policy, assign each query to an arm and look up that
       arm's (latency, recall) from the baseline oracle.
    4. Compute aggregate latency / recall / reward under two reward regimes:
         L_MAX = 500 ms  (original thesis value — miscalibrated)
         L_MAX = 100 ms  (corrected value commensurate with 2–84 ms range)

Policies evaluated:
    static_θ_sweep   — sweep θ from 0.1% to 30% to find the Pareto-optimal
                        threshold for each objective (min latency, max reward)
    static_θ*        — optimal threshold found by sweep
    static_θ_lat     — threshold at latency crossover (~0.28%)
    bandit_softmax   — greedy argmax Q using the converged Q-table from
                       convergence_summary.json (trained at L_MAX=100)
    bandit_egreedy   — same source, ε-greedy Q-table
    oracle           — always pick the arm with higher per-query reward

Key outputs:
    results/router_comparison.json
    results/plots/thesis/fig9_router_comparison.png

Run:
    python 15_router_comparison.py

Prerequisites:
    04, 06, 11 must have run (baselines, bandit benchmark, convergence).
"""

import json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
from pathlib import Path
from collections import defaultdict

from config import (
    RESULTS_DIR, PLOTS_DIR,
    BASELINE_RESULTS, BANDIT_RESULTS, FULL_RESULTS,
    R_TARGET, BETA,
    SELECTIVITY_RARE_MAX, SELECTIVITY_MEDIUM_MAX,
)

THESIS_DIR  = PLOTS_DIR / "thesis"
THESIS_DIR.mkdir(parents=True, exist_ok=True)
OUTPUT_JSON = RESULTS_DIR / "router_comparison.json"
OUTPUT_PNG  = THESIS_DIR  / "fig9_router_comparison.png"

# Reward evaluated under two L_MAX settings to show miscalibration effect
LMAX_COMPARE = [500.0, 100.0]

# Threshold sweep: 50 log-spaced values from 0.1% to 30%
THETA_SWEEP = np.logspace(np.log10(0.001), np.log10(0.30), 60).tolist()

ZONE_COLORS  = {"rare": "#FF9800", "medium": "#4CAF50", "common": "#9C27B0"}


# ── Helpers ───────────────────────────────────────────────────────────────────

def soft_cliff_reward(latency_ms: float, recall: float,
                      lmax: float, r_target: float = R_TARGET,
                      beta: int = BETA) -> float:
    """Soft-cliff reward matching 05_bandit_cbo.py."""
    l_norm = max(0.0, 1.0 - latency_ms / lmax)
    if recall >= r_target:
        return l_norm
    return l_norm * (recall / r_target) ** beta


def load_json(path: Path):
    if not path.exists():
        print(f"  ⚠  Missing: {path.name}")
        return None
    with open(path) as f:
        return json.load(f)


# ── Data loading ──────────────────────────────────────────────────────────────

def build_oracle_table(baseline_records: list) -> dict[int, dict]:
    """
    Returns {query_idx: {"pre": {lat, rec}, "post": {lat, rec}, "sel": float, "zone": str}}
    Uses the median over all records for that (query_idx, strategy) pair.
    """
    raw: dict[int, dict] = defaultdict(lambda: {"pre": [], "post": [], "sel": [], "zone": ""})
    for r in baseline_records:
        # records from 04_baselines.py / 05_bandit_cbo.py use "query_id" (sequential 0-based)
        q   = int(r.get("query_id", r.get("query_idx", -1)))
        if q < 0:
            continue
        s   = r.get("strategy", "")
        lat = float(r.get("latency_ms", 0))
        rec = float(r.get("recall", 0))
        sel = float(r.get("selectivity", 0))
        z   = r.get("zone", "")
        if s == "pre_filter":
            raw[q]["pre"].append((lat, rec))
        elif s == "post_filter":
            raw[q]["post"].append((lat, rec))
        if sel:
            raw[q]["sel"].append(sel)
        if z:
            raw[q]["zone"] = z

    table = {}
    for q, d in raw.items():
        if not d["pre"] or not d["post"]:
            continue
        pre_lats  = [x[0] for x in d["pre"]]
        pre_recs  = [x[1] for x in d["pre"]]
        post_lats = [x[0] for x in d["post"]]
        post_recs = [x[1] for x in d["post"]]
        sel = float(np.mean(d["sel"])) if d["sel"] else 0.0
        table[q] = {
            "pre":  {"lat": float(np.median(pre_lats)),  "rec": float(np.mean(pre_recs))},
            "post": {"lat": float(np.median(post_lats)), "rec": float(np.mean(post_recs))},
            "sel":  sel,
            "zone": d["zone"],
        }
    return table


def build_bandit_routing(bandit_records: list) -> dict[str, dict[int, str]]:
    """
    Returns {strategy: {query_idx: arm_chosen}}
    arm_chosen is inferred: if bandit recall == pre_recall → pre, else post.
    We recover it directly from the "arm" field if present, otherwise infer.
    """
    routing: dict[str, dict[int, str]] = defaultdict(dict)
    for r in bandit_records:
        s   = r.get("strategy", "")
        q   = int(r.get("query_id", r.get("query_idx", -1)))
        if q < 0:
            continue
        # 05_bandit_cbo.py stores the chosen arm as "arm_chosen"; fall back to "arm"
        arm = r.get("arm_chosen", r.get("arm", None))
        if arm and arm in ("pre", "post"):
            routing[s][q] = arm
    return routing


# ── Policy evaluation ─────────────────────────────────────────────────────────

def evaluate_policy(
    oracle: dict[int, dict],
    routing_fn,             # callable(query_info) → "pre" | "post"
    lmax: float,
) -> dict:
    """
    Evaluate a routing policy against the baseline oracle.
    routing_fn receives the oracle row dict and returns "pre" or "post".
    Returns aggregate stats.
    """
    zone_stats: dict[str, dict] = defaultdict(lambda: {
        "lats": [], "recs": [], "rewards": [], "pre_count": 0, "n": 0
    })
    all_lats, all_recs, all_rewards = [], [], []
    total_pre = 0

    for q, info in oracle.items():
        arm = routing_fn(info)
        lat = info[arm]["lat"]
        rec = info[arm]["rec"]
        rew = soft_cliff_reward(lat, rec, lmax)
        z   = info["zone"]
        is_pre = int(arm == "pre")

        zone_stats[z]["lats"].append(lat)
        zone_stats[z]["recs"].append(rec)
        zone_stats[z]["rewards"].append(rew)
        zone_stats[z]["pre_count"] += is_pre
        zone_stats[z]["n"] += 1
        all_lats.append(lat)
        all_recs.append(rec)
        all_rewards.append(rew)
        total_pre += is_pre

    if not all_lats:
        return {}

    per_zone = {}
    for z, d in zone_stats.items():
        per_zone[z] = {
            "lat_mean": round(float(np.mean(d["lats"])),   3),
            "recall":   round(float(np.mean(d["recs"])),   4),
            "reward":   round(float(np.mean(d["rewards"])),4),
            "pre_pct":  round(d["pre_count"] / max(1, d["n"]), 4),
            "n": d["n"],
        }

    return {
        "lat_mean": round(float(np.mean(all_lats)),   3),
        "recall":   round(float(np.mean(all_recs)),   4),
        "reward":   round(float(np.mean(all_rewards)),4),
        "sla_pct":  round(sum(1 for r in all_recs if r >= R_TARGET) / len(all_recs), 4),
        "pre_pct":  round(total_pre / len(oracle), 4),
        "per_zone": per_zone,
    }


def qtable_routing_fn(qtable_buckets: list[dict], oracle: dict[int, dict]):
    """
    Build a routing function from a serialised Q-table
    (list of bucket dicts with keys lo, hi, Q_pre, Q_post).
    """
    def fn(info: dict) -> str:
        sel = info["sel"]
        for b in qtable_buckets:
            if b["lo"] <= sel < b["hi"]:
                if b["Q_pre"] >= b["Q_post"]:
                    return "pre"
                return "post"
        # fallback: use last bucket's preference
        b = qtable_buckets[-1]
        return "pre" if b["Q_pre"] >= b["Q_post"] else "post"
    return fn


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    print("=" * 70)
    print("ROUTER COMPARISON — static threshold vs bandit (offline replay)")
    print("=" * 70)

    # ── Load data ─────────────────────────────────────────────────────────────
    baseline_data = load_json(BASELINE_RESULTS)
    bandit_data   = load_json(BANDIT_RESULTS)
    conv_data     = load_json(RESULTS_DIR / "convergence_summary.json")
    full_data     = load_json(FULL_RESULTS)

    missing = [x is None for x in [baseline_data, bandit_data]]
    if any(missing):
        print("\n  ERROR: Run 04_baselines.py and 06_benchmark.py first.")
        return

    # Normalise: baseline_data may be a list or a dict with "records"
    if isinstance(baseline_data, dict):
        baseline_records = baseline_data.get("records", [])
    else:
        baseline_records = baseline_data

    if isinstance(bandit_data, dict):
        bandit_records = bandit_data.get("records", [])
    else:
        bandit_records = bandit_data

    # Also pull from full_results if available (has both baselines + bandit)
    if full_data is not None:
        full_records = full_data if isinstance(full_data, list) else full_data.get("records", [])
        # Combine: use full_records for richer coverage
        all_records = full_records
    else:
        all_records = baseline_records + bandit_records

    print(f"\n  Baseline records : {len(baseline_records):,}")
    print(f"  Bandit records   : {len(bandit_records):,}")

    # ── Build oracle table ────────────────────────────────────────────────────
    print("\nBuilding per-query oracle table ...")
    oracle = build_oracle_table(all_records)
    print(f"  {len(oracle):,} unique queries with both arms measured")

    if not oracle:
        print("  ERROR: No oracle data — check that pre_filter and post_filter "
              "records share query_idx values with bandit records.")
        return

    # Zone breakdown
    zone_counts: dict[str, int] = defaultdict(int)
    for info in oracle.values():
        zone_counts[info["zone"]] += 1
    print(f"  Zone breakdown: {dict(zone_counts)}")

    # ── Arm economics ─────────────────────────────────────────────────────────
    print("\n" + "─" * 70)
    print("ARM ECONOMICS — measured per zone")
    print("─" * 70)
    print(f"  {'zone':>8}  {'pre lat':>8}  {'pre rec':>8}  "
          f"{'post lat':>9}  {'post rec':>9}  {'optimal arm':>14}")
    print("  " + "-" * 65)
    for zone in ["rare", "medium", "common"]:
        qs = [info for info in oracle.values() if info["zone"] == zone]
        if not qs:
            continue
        pre_lats  = [q["pre"]["lat"]  for q in qs]
        pre_recs  = [q["pre"]["rec"]  for q in qs]
        post_lats = [q["post"]["lat"] for q in qs]
        post_recs = [q["post"]["rec"] for q in qs]
        pre_l  = np.mean(pre_lats)
        pre_r  = np.mean(pre_recs)
        post_l = np.mean(post_lats)
        post_r = np.mean(post_recs)
        # Optimal: if post meets SLA, prefer post (faster); else pre
        opt = "post" if post_r >= R_TARGET else "pre"
        speedup = pre_l / post_l if post_l > 0 else 1.0
        print(f"  {zone:>8}  {pre_l:>7.1f}ms  {pre_r:>8.4f}  "
              f"{post_l:>8.1f}ms  {post_r:>9.4f}  "
              f"{opt:>14}  ({speedup:.0f}× faster)")

    # ── Extract bandit routing ────────────────────────────────────────────────
    bandit_routing = build_bandit_routing(all_records)

    # ── Load converged Q-tables ───────────────────────────────────────────────
    qtable_fns: dict[str, any] = {}
    if conv_data is not None:
        qtables = conv_data.get("qtables", {})
        for mode in ("softmax", "epsilon_greedy"):
            qt = qtables.get(mode)
            if qt and qt.get("buckets"):
                qtable_fns[f"bandit_{mode}_qtable"] = qtable_routing_fn(
                    qt["buckets"], oracle
                )

    # ── Threshold sweep ───────────────────────────────────────────────────────
    print("\n" + "─" * 70)
    print("STATIC THRESHOLD SWEEP")
    print("─" * 70)

    sweep_results: dict[float, dict] = {}
    for lmax in LMAX_COMPARE:
        sweep_results[lmax] = {}
        for theta in THETA_SWEEP:
            fn = lambda info, t=theta: ("pre" if info["sel"] < t else "post")
            sweep_results[lmax][theta] = evaluate_policy(oracle, fn, lmax)

    # Find optimal θ for each L_MAX (maximises reward)
    optimal_theta: dict[float, float] = {}
    for lmax in LMAX_COMPARE:
        best_theta  = max(THETA_SWEEP,
                          key=lambda t: sweep_results[lmax][t].get("reward", 0))
        optimal_theta[lmax] = best_theta

    # Also find θ that minimises latency subject to recall >= R_TARGET
    lat_optimal_theta: dict[float, float] = {}
    for lmax in LMAX_COMPARE:
        feasible = [t for t in THETA_SWEEP
                    if sweep_results[lmax][t].get("recall", 0) >= R_TARGET]
        if feasible:
            lat_optimal_theta[lmax] = min(
                feasible,
                key=lambda t: sweep_results[lmax][t].get("lat_mean", 9999)
            )
        else:
            lat_optimal_theta[lmax] = THETA_SWEEP[0]

    print(f"\n  {'L_MAX':>7}  {'θ* (reward)':>14}  {'θ_lat (min-lat)':>16}")
    for lmax in LMAX_COMPARE:
        print(f"  {lmax:>7.0f}ms  {optimal_theta[lmax]*100:>13.2f}%  "
              f"{lat_optimal_theta[lmax]*100:>15.2f}%")

    # ── Policy evaluation table ───────────────────────────────────────────────
    all_policy_results: dict = {}

    for lmax in LMAX_COMPARE:
        print(f"\n{'─'*70}")
        print(f"POLICY COMPARISON — L_MAX = {lmax} ms")
        print(f"{'─'*70}")
        print(f"  {'policy':35s}  {'lat_mean':>9}  {'recall':>8}  "
              f"{'reward':>8}  {'pre%':>6}  {'vs static θ*':>14}")
        print("  " + "-" * 80)

        # Static threshold variants
        policies = [
            ("static_θ* (reward-opt)",
             lambda info, t=optimal_theta[lmax]: ("pre" if info["sel"] < t else "post")),
            ("static_θ_lat (lat-opt)",
             lambda info, t=lat_optimal_theta[lmax]: ("pre" if info["sel"] < t else "post")),
            ("static_θ=1.4% (reported)",
             lambda info: ("pre" if info["sel"] < 0.014 else "post")),
            ("static_θ=0.28% (lat-xover)",
             lambda info: ("pre" if info["sel"] < 0.0028 else "post")),
        ]

        # Bandit from recorded routing
        for mode_key in ("bandit_softmax", "bandit_epsilon_greedy"):
            mode_routing = bandit_routing.get(mode_key, {})
            if mode_routing:
                policies.append((
                    f"{mode_key} (recorded)",
                    lambda info, r=mode_routing: r.get(
                        list(oracle.keys())[0], "post"
                    ) if not r else r.get(
                        next((q for q in oracle if q in r), -1), "post"
                    ),
                ))
                # Better: build per-query fn
                _r = dict(mode_routing)
                policies[-1] = (
                    f"{mode_key} (recorded)",
                    lambda info, _q=None, _r=_r: _r.get(
                        _q, "post"
                    ) if _q is not None else "post"
                )

        # Bandit from Q-table (greedy policy, independent of recorded routing)
        for qt_name, qt_fn in qtable_fns.items():
            policies.append((f"{qt_name} (greedy)", qt_fn))

        # Oracle: always pick arm with higher per-query reward under current lmax
        policies.append((
            "oracle (best arm per query)",
            lambda info, l=lmax: (
                "pre"
                if soft_cliff_reward(info["pre"]["lat"],  info["pre"]["rec"],  l) >=
                   soft_cliff_reward(info["post"]["lat"], info["post"]["rec"], l)
                else "post"
            ),
        ))

        baseline_reward = None
        policy_rows = []

        for name, fn in policies:
            # For recorded bandit routing, we need to map query_idx properly
            if "recorded" in name:
                mode_key = name.split(" ")[0] + "_" + name.split(" ")[1].rstrip(")")
                recorded = bandit_routing.get(
                    "bandit_softmax"   if "softmax"  in name else
                    "bandit_epsilon_greedy", {}
                )
                if not recorded:
                    continue
                def _make_recorded_fn(routing_dict):
                    # We need query_idx — build a lookup from oracle keys
                    oracle_keys = list(oracle.keys())
                    def _fn(info):
                        # Find the query_idx by matching selectivity/zone
                        # This is inexact; use the best match
                        for qidx in oracle_keys:
                            if oracle[qidx] is info:
                                return routing_dict.get(qidx, "post")
                        return "post"
                    return _fn
                fn = _make_recorded_fn(recorded)

            res = evaluate_policy(oracle, fn, lmax)
            if not res:
                continue

            if baseline_reward is None:
                baseline_reward = res["reward"]

            rel = res["lat_mean"] / (
                evaluate_policy(
                    oracle,
                    lambda info, t=optimal_theta[lmax]: ("pre" if info["sel"] < t else "post"),
                    lmax
                )["lat_mean"]
            ) if "static_θ*" not in name else 1.0

            policy_rows.append({
                "policy":     name,
                "lmax":       lmax,
                "lat_mean":   res["lat_mean"],
                "recall":     res["recall"],
                "reward":     res["reward"],
                "pre_pct":    res["pre_pct"],
                "sla_pct":    res["sla_pct"],
                "per_zone":   res.get("per_zone", {}),
            })

            star = " ← θ*" if "reward-opt" in name else ""
            print(f"  {name:35s}  {res['lat_mean']:>8.2f}ms  "
                  f"{res['recall']:>8.4f}  {res['reward']:>8.4f}  "
                  f"{res['pre_pct']*100:>5.0f}%{star}")

        all_policy_results[str(int(lmax))] = policy_rows

    # ── Crossover selectivity ─────────────────────────────────────────────────
    print("\n" + "─" * 70)
    print("LATENCY CROSSOVER — selectivity where pre-lat ≈ post-lat")
    print("─" * 70)
    # For each θ in sweep find where policy switches and latency difference
    # goes from positive to negative
    crossover_estimates = []
    for i in range(len(THETA_SWEEP) - 1):
        t_lo = THETA_SWEEP[i]
        t_hi = THETA_SWEEP[i + 1]
        lat_lo = sweep_results[100.0][t_lo].get("lat_mean", 9999)
        lat_hi = sweep_results[100.0][t_hi].get("lat_mean", 9999)
        if lat_lo > lat_hi:   # latency is decreasing — post starts winning
            crossover_estimates.append((t_lo + t_hi) / 2)
            if len(crossover_estimates) == 1:
                print(f"  First latency crossover at θ ≈ {crossover_estimates[0]*100:.2f}%")

    # ── Save JSON ─────────────────────────────────────────────────────────────
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    # Build sweep_export (convert float keys to strings for JSON)
    sweep_export = {}
    for lmax in LMAX_COMPARE:
        sweep_export[str(int(lmax))] = [
            {"theta": round(t, 6), **v}
            for t, v in sweep_results[lmax].items()
        ]

    output = {
        "optimal_theta_by_lmax": {str(int(k)): round(v, 6)
                                   for k, v in optimal_theta.items()},
        "lat_optimal_theta_by_lmax": {str(int(k)): round(v, 6)
                                       for k, v in lat_optimal_theta.items()},
        "policies_by_lmax": all_policy_results,
        "threshold_sweep":   sweep_export,
    }
    with open(OUTPUT_JSON, "w") as f:
        json.dump(output, f, indent=2)
    print(f"\nSaved JSON → {OUTPUT_JSON}")

    # ── Plot ──────────────────────────────────────────────────────────────────
    print("Generating figure ...")
    _plot(sweep_results, all_policy_results, optimal_theta, lat_optimal_theta)
    print(f"Saved plot  → {OUTPUT_PNG}")
    print("\nDone.")


def _plot(sweep_results, policy_results, optimal_theta, lat_optimal_theta):
    fig = plt.figure(figsize=(16, 11))
    fig.suptitle("Router Comparison: Static Threshold vs Bandit\n"
                 "(Offline Replay on Baseline Oracle)",
                 fontsize=13, fontweight="bold")

    gs = plt.GridSpec(2, 3, figure=fig, hspace=0.45, wspace=0.35)

    theta_pct = [t * 100 for t in THETA_SWEEP]

    lmax_styles = {500.0: ("--", "#F44336", "L_MAX=500 ms (original)"),
                   100.0: ("-",  "#2196F3", "L_MAX=100 ms (corrected)")}

    # ── Row 0, Col 0: Mean latency vs θ ──────────────────────────────────────
    ax_lat = fig.add_subplot(gs[0, 0])
    for lmax, (ls, col, lbl) in lmax_styles.items():
        ys = [sweep_results[lmax][t]["lat_mean"] for t in THETA_SWEEP]
        ax_lat.plot(theta_pct, ys, ls=ls, color=col, lw=2, label=lbl)
    ax_lat.axvline(optimal_theta[100.0]  * 100, color="#2196F3", lw=1.2,
                   ls=":", alpha=0.7, label=f"θ*(100ms)={optimal_theta[100.0]*100:.1f}%")
    ax_lat.axvline(optimal_theta[500.0]  * 100, color="#F44336", lw=1.2,
                   ls=":", alpha=0.7, label=f"θ*(500ms)={optimal_theta[500.0]*100:.1f}%")
    ax_lat.set_xscale("log")
    ax_lat.set_xticks([0.1, 0.5, 1, 3, 5, 10, 20])
    ax_lat.xaxis.set_major_formatter(
        mticker.FuncFormatter(lambda v, _: f"{v:.0f}%" if v >= 1 else f"{v:.1f}%")
    )
    ax_lat.set_xlabel("Threshold θ (selectivity)", fontsize=10)
    ax_lat.set_ylabel("Mean latency (ms)", fontsize=10)
    ax_lat.set_title("Mean Latency vs θ", fontsize=11)
    ax_lat.legend(fontsize=7.5)
    ax_lat.grid(True, which="both", alpha=0.3)

    # ── Row 0, Col 1: Mean recall vs θ ───────────────────────────────────────
    ax_rec = fig.add_subplot(gs[0, 1])
    for lmax, (ls, col, lbl) in lmax_styles.items():
        ys = [sweep_results[lmax][t]["recall"] * 100 for t in THETA_SWEEP]
        ax_rec.plot(theta_pct, ys, ls=ls, color=col, lw=2, label=lbl)
    ax_rec.axhline(R_TARGET * 100, color="black", lw=1.2, ls="--",
                   alpha=0.6, label="95% SLA")
    ax_rec.set_xscale("log")
    ax_rec.set_xticks([0.1, 0.5, 1, 3, 5, 10, 20])
    ax_rec.xaxis.set_major_formatter(
        mticker.FuncFormatter(lambda v, _: f"{v:.0f}%" if v >= 1 else f"{v:.1f}%")
    )
    ax_rec.set_xlabel("Threshold θ (selectivity)", fontsize=10)
    ax_rec.set_ylabel("Mean Recall@10 (%)", fontsize=10)
    ax_rec.set_title("Mean Recall@10 vs θ", fontsize=11)
    ax_rec.set_ylim(60, 102)
    ax_rec.legend(fontsize=7.5)
    ax_rec.grid(True, which="both", alpha=0.3)

    # ── Row 0, Col 2: Reward vs θ (both L_MAX) ───────────────────────────────
    ax_rew = fig.add_subplot(gs[0, 2])
    for lmax, (ls, col, lbl) in lmax_styles.items():
        ys     = [sweep_results[lmax][t]["reward"] for t in THETA_SWEEP]
        best_t = optimal_theta[lmax]
        best_r = sweep_results[lmax][best_t]["reward"]
        ax_rew.plot(theta_pct, ys, ls=ls, color=col, lw=2, label=lbl)
        ax_rew.scatter([best_t * 100], [best_r], color=col, s=80, zorder=5)
        ax_rew.annotate(f"θ*={best_t*100:.1f}%",
                        (best_t * 100, best_r),
                        textcoords="offset points", xytext=(5, -10),
                        fontsize=8, color=col)
    ax_rew.set_xscale("log")
    ax_rew.set_xticks([0.1, 0.5, 1, 3, 5, 10, 20])
    ax_rew.xaxis.set_major_formatter(
        mticker.FuncFormatter(lambda v, _: f"{v:.0f}%" if v >= 1 else f"{v:.1f}%")
    )
    ax_rew.set_xlabel("Threshold θ (selectivity)", fontsize=10)
    ax_rew.set_ylabel("Mean reward", fontsize=10)
    ax_rew.set_title("Reward vs θ (both L_MAX)", fontsize=11)
    ax_rew.legend(fontsize=7.5)
    ax_rew.grid(True, which="both", alpha=0.3)

    # ── Row 1: Policy comparison bar chart for each L_MAX ────────────────────
    policy_colors = {
        "static":  "#607D8B",
        "bandit":  "#4CAF50",
        "oracle":  "#FF9800",
    }

    for col_idx, lmax in enumerate([500.0, 100.0]):
        rows = policy_results.get(str(int(lmax)), [])
        if not rows:
            continue

        # Pick 4 representative policies for clarity
        keep = ["static_θ*", "static_θ=1.4%", "bandit_softmax_qtable",
                "bandit_epsilon_greedy_qtable", "oracle"]
        display = [r for r in rows
                   if any(k in r["policy"] for k in keep)]
        if not display:
            display = rows[:5]

        names   = [r["policy"].replace(" (recorded)", "").replace(" (greedy)", "")
                   for r in display]
        lats    = [r["lat_mean"]  for r in display]
        recalls = [r["recall"] * 100 for r in display]
        rewards = [r["reward"]   for r in display]

        # Shorten names for display
        short_names = []
        for n in names:
            n = n.replace("bandit_softmax_qtable",    "Bandit\nSoftmax")
            n = n.replace("bandit_epsilon_greedy_qtable", "Bandit\nε-Greedy")
            n = n.replace("static_θ* (reward-opt)",   "Static θ*\n(reward)")
            n = n.replace("static_θ=1.4% (reported)", "Static\nθ=1.4%")
            n = n.replace("oracle (best arm per query)", "Oracle")
            short_names.append(n)

        bar_colors = []
        for n in names:
            if "oracle" in n.lower():
                bar_colors.append(policy_colors["oracle"])
            elif "bandit" in n.lower():
                bar_colors.append(policy_colors["bandit"])
            else:
                bar_colors.append(policy_colors["static"])

        x = np.arange(len(display))

        # Latency subplot
        ax_b = fig.add_subplot(gs[1, col_idx])
        bars = ax_b.bar(x, lats, color=bar_colors, alpha=0.85)
        for bar, v in zip(bars, lats):
            ax_b.text(bar.get_x() + bar.get_width()/2,
                      bar.get_height() * 1.03,
                      f"{v:.1f}", ha="center", fontsize=8)
        ax_b.set_xticks(x)
        ax_b.set_xticklabels(short_names, fontsize=8)
        ax_b.set_ylabel("Mean latency (ms)", fontsize=10)
        ax_b.set_title(f"Policy Latency — L_MAX={lmax:.0f} ms", fontsize=11)
        ax_b.grid(True, axis="y", alpha=0.3)
        # Colour legend
        from matplotlib.patches import Patch
        ax_b.legend(handles=[
            Patch(color=policy_colors["static"], label="Static threshold"),
            Patch(color=policy_colors["bandit"], label="Bandit (Q-table)"),
            Patch(color=policy_colors["oracle"], label="Oracle"),
        ], fontsize=8, loc="upper right")

    # ── Row 1, Col 2: Reward gradient illustration ────────────────────────────
    ax_grad = fig.add_subplot(gs[1, 2])
    lat_range = np.linspace(1, 100, 200)
    for lmax, (ls, col, lbl) in lmax_styles.items():
        rew_vals = 1.0 - lat_range / lmax
        ax_grad.plot(lat_range, rew_vals, ls=ls, color=col, lw=2.5, label=lbl)
    ax_grad.axvspan(2,  84, alpha=0.1, color="steelblue",
                    label="Operating range (2–84 ms)")
    ax_grad.set_xlabel("Latency (ms)", fontsize=10)
    ax_grad.set_ylabel("Reward term  1 − lat / L_MAX", fontsize=10)
    ax_grad.set_title("Reward Gradient vs L_MAX\n(operating range shaded)",
                      fontsize=11)
    ax_grad.legend(fontsize=8)
    ax_grad.grid(True, alpha=0.3)

    plt.savefig(OUTPUT_PNG, dpi=150, bbox_inches="tight")
    plt.close()


if __name__ == "__main__":
    main()
