"""
13_estimator_eval.py — Reservoir selectivity estimator evaluation.

All prior benchmarks (04, 05, 06, 07, 11, 12) used use_true_selectivity=True
(oracle mode): the bandit received the exact pre-computed selectivity for each
query.  In production, selectivity must be estimated from a streaming reservoir
sample of previously seen filter values.

This script closes the oracle-to-production gap by measuring:

  Part A — Estimator accuracy:
      For each GT query, compare the reservoir estimator's predicted selectivity
      against the true selectivity.  Report:
        • Mean absolute error (MAE)
        • Zone classification accuracy (does estimated zone = true zone?)
        • Selectivity ratio (estimated / true) — bias direction

  Part B — Routing quality under estimation noise:
      Run bandit_softmax with use_true_selectivity=False.
      Compare recall/routing/latency against the oracle run.
      Measure the "estimation degradation": how much does noise hurt?

  Part C — Warm vs cold estimator:
      The reservoir estimator improves as it sees more queries.
      Compare routing quality at:
        • Cold (first pass, estimator has seen <1200 queries)
        • Warm (later passes, estimator has seen 6000+ queries)

Run:
    python 13_estimator_eval.py

Prerequisites:
    01 → 05 must have run.
    results/bandit_results.json must exist (produced by 05_bandit_cbo.py) — used
    to extract the estimator comparison records (bandit_softmax_est strategy).

Output:
    results/estimator_eval.json
    results/plots/estimator_accuracy.png
    results/plots/estimator_routing.png
"""

import json
import sys
import importlib.util
import numpy as np
import hnswlib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
from pathlib import Path
from collections import defaultdict
from tqdm import tqdm

from config import (
    EMBEDDINGS_NPY, GROUND_TRUTH, HNSW_INDEX, BANDIT_RESULTS,
    RESULTS_DIR, PLOTS_DIR,
    K, HNSW_EF_SEARCH, RANDOM_SEED,
    SELECTIVITY_RARE_MAX, SELECTIVITY_MEDIUM_MAX,
)

PLOTS_DIR.mkdir(parents=True, exist_ok=True)
OUTPUT_JSON = RESULTS_DIR / "estimator_eval.json"

N_CYCLES = 10   # match main benchmark


# ── Helpers ───────────────────────────────────────────────────────────────────

def zone_for(sel: float) -> str:
    if sel <= SELECTIVITY_RARE_MAX:
        return "rare"
    elif sel <= SELECTIVITY_MEDIUM_MAX:
        return "medium"
    return "common"


def recall_at_k(retrieved, true_neighbors, k):
    if not true_neighbors:
        return 0.0
    true_set = set(true_neighbors[:k])
    return sum(1 for r in retrieved[:k] if r in true_set) / min(k, len(true_set))


def load_bandit_class():
    script_path = Path(__file__).parent / "05_bandit_cbo.py"
    spec = importlib.util.spec_from_file_location("bandit_cbo_mod", script_path)
    mod  = importlib.util.module_from_spec(spec)
    sys.modules["bandit_cbo_mod"] = mod
    spec.loader.exec_module(mod)
    return mod.BanditCBORunner


# ── Part A — Estimator Accuracy ───────────────────────────────────────────────

def eval_estimator_accuracy(
    embeddings: np.ndarray,
    gt_queries: list[dict],
    BanditCBORunner,
    n_cycles: int,
) -> list[dict]:
    """
    Run n_cycles with the estimator active.  For each query, record
    true_sel and estimated_sel, and compare.
    """
    N = len(embeddings)
    # We don't need the index for accuracy — just use pre-filter runner without index
    # Actually we need an index object. Load it.
    index = hnswlib.Index(space="cosine", dim=embeddings.shape[1])
    index.load_index(str(HNSW_INDEX), max_elements=N)
    index.set_ef(HNSW_EF_SEARCH)

    runner = BanditCBORunner(embeddings, index, N, mode="softmax")

    import random as _rng
    _rng.seed(RANDOM_SEED)
    shuffled = list(gt_queries) * n_cycles
    _rng.shuffle(shuffled)

    records = []
    for qt in tqdm(shuffled, desc="  Estimator accuracy run", leave=False):
        query_idx = int(qt["query_idx"])
        cand_idxs = np.array(
            [i for i in qt["candidate_idxs"] if i != query_idx], dtype=np.int64
        )
        query_vec = embeddings[query_idx].astype(np.float32)
        true_sel  = qt["selectivity"]

        # Run with estimator (use_true_selectivity=False)
        result = runner.query(query_vec, cand_idxs, k=K, true_selectivity=None)
        est_sel = result["selectivity"]   # estimated selectivity

        rec = recall_at_k(result["retrieved"], qt["true_neighbors"], K)
        runner.observe(result, rec)

        true_zone = zone_for(true_sel)
        est_zone  = zone_for(est_sel)

        records.append({
            "true_sel":      true_sel,
            "est_sel":       est_sel,
            "true_zone":     true_zone,
            "est_zone":      est_zone,
            "zone_correct":  true_zone == est_zone,
            "abs_err":       abs(true_sel - est_sel),
            "rel_err":       abs(true_sel - est_sel) / (true_sel + 1e-9),
            "ratio":         est_sel / (true_sel + 1e-9),
            "arm":           result["arm"],
            "recall":        rec,
            "latency_ms":    result["latency_ms"],
            "query_count":   runner.bandit.query_count,
        })

    return records


def summarise_accuracy(records: list[dict]) -> dict:
    by_zone = defaultdict(list)
    for r in records:
        by_zone[r["true_zone"]].append(r)

    summary = {}
    for zone, recs in by_zone.items():
        abs_errs  = [r["abs_err"] for r in recs]
        rel_errs  = [r["rel_err"] for r in recs]
        ratios    = [r["ratio"]   for r in recs]
        correct   = [r["zone_correct"] for r in recs]
        summary[zone] = {
            "n":                len(recs),
            "mae":              round(float(np.mean(abs_errs)), 6),
            "mae_pct":          round(float(np.mean(abs_errs)) * 100, 4),
            "median_rel_err":   round(float(np.median(rel_errs)), 4),
            "mean_ratio":       round(float(np.mean(ratios)), 4),
            "zone_accuracy":    round(float(np.mean(correct)), 4),
        }

    overall_correct = np.mean([r["zone_correct"] for r in records])
    overall_mae     = np.mean([r["abs_err"]      for r in records])
    summary["overall"] = {
        "n":             len(records),
        "mae":           round(float(overall_mae), 6),
        "mae_pct":       round(float(overall_mae) * 100, 4),
        "zone_accuracy": round(float(overall_correct), 4),
    }
    return summary


# ── Part B — Oracle vs Estimator comparison ───────────────────────────────────

def load_oracle_and_est_from_results() -> tuple[dict, dict]:
    """
    Extract per-zone recall/routing from existing bandit_results.json for
    bandit_softmax (oracle) and bandit_softmax_est (estimator) strategies.
    """
    if not BANDIT_RESULTS.exists():
        return {}, {}

    with open(BANDIT_RESULTS) as f:
        data = json.load(f)

    oracle_by_zone: dict[str, list] = defaultdict(list)
    est_by_zone:    dict[str, list] = defaultdict(list)

    for r in data:
        if r["strategy"] == "bandit_softmax":
            oracle_by_zone[r["zone"]].append(r)
        elif r["strategy"] == "bandit_softmax_est":
            est_by_zone[r["zone"]].append(r)

    def zone_stats(by_zone):
        out = {}
        for zone, recs in by_zone.items():
            out[zone] = {
                "recall":    round(float(np.mean([r["recall"] for r in recs])), 4),
                "pre_pct":   round(float(np.mean([r["arm_chosen"] == "pre" for r in recs])), 4),
                "lat_p50_ms":round(float(np.percentile([r["latency_ms"] for r in recs], 50)), 3),
                "n":         len(recs),
            }
        return out

    return zone_stats(oracle_by_zone), zone_stats(est_by_zone)


# ── Part C — Warm vs Cold estimator ───────────────────────────────────────────

def cold_vs_warm_analysis(acc_records: list[dict]) -> dict:
    """
    Split accuracy records into cold (first 1200 queries) vs warm (rest).
    """
    cold = [r for r in acc_records if r["query_count"] <= 1200]
    warm = [r for r in acc_records if r["query_count"] >  1200]

    def stats(recs):
        if not recs:
            return {}
        return {
            "n":             len(recs),
            "mae_pct":       round(float(np.mean([r["abs_err"] for r in recs])) * 100, 4),
            "zone_accuracy": round(float(np.mean([r["zone_correct"] for r in recs])), 4),
            "recall":        round(float(np.mean([r["recall"] for r in recs])), 4),
            "pre_pct":       round(float(np.mean([r["arm"] == "pre" for r in recs])), 4),
        }

    return {"cold": stats(cold), "warm": stats(warm)}


# ── Plots ─────────────────────────────────────────────────────────────────────

def plot_estimator_accuracy(acc_records: list[dict], output_path: Path):
    zone_colors = {"rare": "#FF9800", "medium": "#4CAF50", "common": "#9C27B0"}
    zones = ["rare", "medium", "common"]

    by_zone = defaultdict(list)
    for r in acc_records:
        by_zone[r["true_zone"]].append(r)

    fig, axes = plt.subplots(1, 3, figsize=(15, 5))

    # Left: True vs Estimated selectivity scatter
    ax = axes[0]
    for zone in zones:
        recs = by_zone[zone]
        if not recs:
            continue
        # Sample for readability
        sample = recs[::max(1, len(recs)//300)]
        xs = [r["true_sel"] * 100 for r in sample]
        ys = [r["est_sel"]  * 100 for r in sample]
        ax.scatter(xs, ys, color=zone_colors[zone], alpha=0.3, s=8, label=zone.capitalize())
    # Perfect prediction line
    max_val = max(r["true_sel"] for r in acc_records) * 100
    ax.plot([0, max_val], [0, max_val], "k--", lw=1.2, alpha=0.6, label="Perfect")
    # Zone boundaries
    for bnd in [SELECTIVITY_RARE_MAX * 100, SELECTIVITY_MEDIUM_MAX * 100]:
        ax.axhline(bnd, color="gray", lw=0.8, ls=":", alpha=0.5)
        ax.axvline(bnd, color="gray", lw=0.8, ls=":", alpha=0.5)
    ax.set_xlabel("True Selectivity (%)", fontsize=11)
    ax.set_ylabel("Estimated Selectivity (%)", fontsize=11)
    ax.set_title("Estimator: True vs Predicted Selectivity", fontsize=12)
    ax.legend(fontsize=9, markerscale=3)
    ax.grid(True, alpha=0.3)

    # Middle: MAE by zone bar
    ax2 = axes[1]
    maes = []
    zone_accs = []
    for zone in zones:
        recs = by_zone[zone]
        maes.append(float(np.mean([r["abs_err"] for r in recs])) * 100 if recs else 0)
        zone_accs.append(float(np.mean([r["zone_correct"] for r in recs])) * 100 if recs else 0)

    x = np.arange(len(zones))
    bars = ax2.bar(x - 0.2, maes, 0.4, color=[zone_colors[z] for z in zones],
                   alpha=0.8, label="MAE (%)")
    ax2_r = ax2.twinx()
    ax2_r.bar(x + 0.2, zone_accs, 0.4, color=[zone_colors[z] for z in zones],
              alpha=0.4, label="Zone accuracy (%)")
    ax2.set_xticks(x)
    ax2.set_xticklabels([z.capitalize() for z in zones])
    ax2.set_ylabel("MAE (selectivity %)", fontsize=10)
    ax2_r.set_ylabel("Zone classification accuracy (%)", fontsize=10)
    ax2_r.set_ylim(0, 110)
    ax2.set_title("MAE and Zone Classification Accuracy", fontsize=12)
    ax2.grid(True, axis="y", alpha=0.3)

    # Add text labels
    for bar, mae in zip(bars, maes):
        ax2.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.05,
                 f"{mae:.2f}%", ha="center", va="bottom", fontsize=8)

    # Right: Cold vs Warm zone accuracy
    ax3 = axes[2]
    cold = [r for r in acc_records if r["query_count"] <= 1200]
    warm = [r for r in acc_records if r["query_count"] >  1200]

    for phase_recs, phase_label, offset, alpha in [
        (cold, "Cold (epoch 1)", -0.2, 0.9),
        (warm, "Warm (epochs 2-10)", 0.2, 0.55),
    ]:
        by_z = defaultdict(list)
        for r in phase_recs:
            by_z[r["true_zone"]].append(r)
        accs = [float(np.mean([r["zone_correct"] for r in by_z[z]])) * 100
                if by_z[z] else 0 for z in zones]
        ax3.bar(x + offset, accs, 0.35,
                color=[zone_colors[z] for z in zones], alpha=alpha, label=phase_label)

    ax3.axhline(100, color="gray", lw=0.8, ls=":", alpha=0.5)
    ax3.set_xticks(x)
    ax3.set_xticklabels([z.capitalize() for z in zones])
    ax3.set_ylabel("Zone classification accuracy (%)", fontsize=10)
    ax3.set_title("Zone Accuracy: Cold vs Warm Estimator", fontsize=12)
    ax3.set_ylim(0, 110)
    ax3.legend(fontsize=9)
    ax3.grid(True, axis="y", alpha=0.3)

    fig.suptitle("Selectivity Estimator Accuracy Analysis", fontsize=13, fontweight="bold")
    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Saved → {output_path}")


def plot_oracle_vs_estimator(oracle_stats: dict, est_stats: dict, output_path: Path):
    zones       = ["rare", "medium", "common"]
    zone_colors = {"rare": "#FF9800", "medium": "#4CAF50", "common": "#9C27B0"}
    metrics     = [("recall", "Recall@10 (%)"), ("pre_pct", "Pre-filter %"), ("lat_p50_ms", "Latency p50 (ms)")]

    x = np.arange(len(zones))
    fig, axes = plt.subplots(1, 3, figsize=(14, 5))

    for ax, (metric, ylabel) in zip(axes, metrics):
        oracle_vals = [oracle_stats.get(z, {}).get(metric, 0) for z in zones]
        est_vals    = [est_stats.get(z, {}).get(metric, 0)    for z in zones]

        # Scale recall and pre_pct to %
        if metric in ("recall", "pre_pct"):
            oracle_vals = [v * 100 for v in oracle_vals]
            est_vals    = [v * 100 for v in est_vals]

        ax.bar(x - 0.2, oracle_vals, 0.4,
               color=[zone_colors[z] for z in zones], alpha=0.9, label="Oracle selectivity")
        ax.bar(x + 0.2, est_vals, 0.4,
               color=[zone_colors[z] for z in zones], alpha=0.45, label="Estimated selectivity")

        if metric == "recall":
            ax.axhline(95, color="black", lw=1, ls="--", alpha=0.6, label="95% SLA")
            ax.set_ylim(85, 102)

        ax.set_xticks(x)
        ax.set_xticklabels([z.capitalize() for z in zones])
        ax.set_ylabel(ylabel, fontsize=10)
        ax.set_title(ylabel, fontsize=11)
        ax.legend(fontsize=8)
        ax.grid(True, axis="y", alpha=0.3)

    fig.suptitle("Oracle vs Reservoir Estimator — Routing Quality Comparison",
                 fontsize=13, fontweight="bold")
    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Saved → {output_path}")


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    print("=" * 70)
    print("ESTIMATOR EVALUATION — Reservoir selectivity estimator")
    print("=" * 70)

    print("\nLoading embeddings ...")
    embeddings = np.load(EMBEDDINGS_NPY).astype(np.float32)
    N = len(embeddings)
    print(f"  {N:,} × {embeddings.shape[1]}")

    print("Loading ground truth ...")
    with open(GROUND_TRUTH) as f:
        gt_queries = json.load(f)
    print(f"  {len(gt_queries)} queries")

    BanditCBORunner = load_bandit_class()

    # ── Part A ─────────────────────────────────────────────────────────────────
    print(f"\n[Part A] Running estimator accuracy evaluation ({N_CYCLES} cycles) ...")
    acc_records = eval_estimator_accuracy(embeddings, gt_queries, BanditCBORunner, N_CYCLES)

    acc_summary = summarise_accuracy(acc_records)
    print("\n  Estimator accuracy by zone:")
    print(f"  {'Zone':>8}  {'MAE%':>8}  {'Rel err':>9}  {'Mean ratio':>11}  {'Zone acc':>10}")
    print("  " + "-" * 55)
    for zone in ["rare", "medium", "common", "overall"]:
        s = acc_summary[zone]
        print(f"  {zone:>8}  {s['mae_pct']:>8.4f}  "
              f"{s.get('median_rel_err', 0)*100:>8.1f}%  "
              f"{s.get('mean_ratio', 1):>11.3f}  "
              f"{s['zone_accuracy']*100:>9.1f}%")

    # ── Part B ─────────────────────────────────────────────────────────────────
    print("\n[Part B] Loading oracle vs estimator comparison from bandit_results.json ...")
    oracle_stats, est_stats = load_oracle_and_est_from_results()

    if oracle_stats and est_stats:
        print("\n  Oracle (true selectivity) vs Estimator (reservoir):")
        print(f"  {'Zone':>8}  {'Oracle rec':>11}  {'Est rec':>8}  "
              f"{'Δrec':>6}  {'Oracle pre%':>12}  {'Est pre%':>9}")
        print("  " + "-" * 65)
        for zone in ["rare", "medium", "common"]:
            o = oracle_stats.get(zone, {})
            e = est_stats.get(zone, {})
            delta = (e.get("recall", 0) - o.get("recall", 0)) * 100
            print(f"  {zone:>8}  {o.get('recall',0)*100:>10.2f}%  "
                  f"{e.get('recall',0)*100:>7.2f}%  {delta:>+6.2f}pp  "
                  f"{o.get('pre_pct',0)*100:>11.1f}%  "
                  f"{e.get('pre_pct',0)*100:>8.1f}%")
    else:
        print("  bandit_results.json not found or missing est strategy — skipping Part B comparison.")

    # ── Part C ─────────────────────────────────────────────────────────────────
    print("\n[Part C] Cold vs Warm estimator analysis ...")
    cw = cold_vs_warm_analysis(acc_records)
    print(f"\n  Cold estimator (epoch 1, n={cw['cold']['n']}):")
    print(f"    MAE:           {cw['cold']['mae_pct']:.4f}%")
    print(f"    Zone accuracy: {cw['cold']['zone_accuracy']*100:.1f}%")
    print(f"    Recall:        {cw['cold']['recall']*100:.2f}%")
    print(f"\n  Warm estimator (epochs 2-10, n={cw['warm']['n']}):")
    print(f"    MAE:           {cw['warm']['mae_pct']:.4f}%")
    print(f"    Zone accuracy: {cw['warm']['zone_accuracy']*100:.1f}%")
    print(f"    Recall:        {cw['warm']['recall']*100:.2f}%")

    # ── Plots ──────────────────────────────────────────────────────────────────
    print("\nGenerating plots ...")
    plot_estimator_accuracy(acc_records, PLOTS_DIR / "estimator_accuracy.png")
    if oracle_stats and est_stats:
        plot_oracle_vs_estimator(oracle_stats, est_stats, PLOTS_DIR / "estimator_routing.png")

    # ── Save JSON ──────────────────────────────────────────────────────────────
    out = {
        "accuracy_summary": acc_summary,
        "cold_vs_warm":     cw,
        "oracle_stats":     oracle_stats,
        "estimator_stats":  est_stats,
    }
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    with open(OUTPUT_JSON, "w") as f:
        json.dump(out, f, indent=2)
    print(f"\nSaved JSON → {OUTPUT_JSON}")
    print("\nDone.")


if __name__ == "__main__":
    main()
