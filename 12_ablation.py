"""
12_ablation.py — Guardrail + hyperparameter ablation study.

Four ablation experiments:

  Ablation 1 — Guardrails disabled:
      Run the bandit with sigma_lower=0 and sigma_upper=1.0 (no forced routing).
      Show how many rare-zone queries get misrouted to post-filter and what
      recall drop results.  Quantifies the guardrails' contribution.

  Ablation 2 — Softmax temperature sweep:
      Run bandit_softmax at τ ∈ {0.01, 0.05 (default), 0.1, 0.5}.
      Show recall and routing distribution sensitivity to temperature.

  Ablation 3 — N_WARMUP sweep:
      Run bandit at N_WARMUP ∈ {200, 500, 2000 (default), 5000}.
      Show how early vs late Phase 2 firing affects Q-table quality and
      convergence speed.

  Ablation 4 — L_MAX reward calibration sweep:
      Run bandit at L_MAX_MS ∈ {50, 100 (default), 200, 500}.
      L_MAX normalises the latency component of the reward:
        reward_lat = 1 − latency / L_MAX
      When L_MAX >> actual latency range the reward gradient becomes invisible
      to the optimizer and it over-routes to pre-filter chasing recall.
      This ablation quantifies the sensitivity and validates L_MAX = 100 ms.

Run:
    python 12_ablation.py

Prerequisites:
    01 → 05 must have run (embeddings, HNSW index, ground truth).

Output:
    results/ablation_results.json
    results/plots/ablation_guardrail.png
    results/plots/ablation_temperature.png
    results/plots/ablation_warmup.png
    results/plots/ablation_lmax.png
"""

import json
import sys
import importlib.util
import numpy as np
import hnswlib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from pathlib import Path
from collections import defaultdict
from tqdm import tqdm

from config import (
    EMBEDDINGS_NPY, GROUND_TRUTH, HNSW_INDEX,
    RESULTS_DIR, PLOTS_DIR,
    K, HNSW_EF_SEARCH, RANDOM_SEED,
    SELECTIVITY_RARE_MAX, SELECTIVITY_MEDIUM_MAX,
    TAU, N_WARMUP,
)

PLOTS_DIR.mkdir(parents=True, exist_ok=True)
OUTPUT_JSON = RESULTS_DIR / "ablation_results.json"

# Ablation 1: guardrail variants
GUARDRAIL_VARIANTS = [
    {"label": "No guardrails",        "sigma_lower": 0.0,    "sigma_upper": 1.0},
    {"label": "Lower only",           "sigma_lower": 0.001,  "sigma_upper": 1.0},
    {"label": "Both (default)",       "sigma_lower": 0.001,  "sigma_upper": 0.95},
]

# Ablation 2: softmax temperature
TAU_VARIANTS = [0.01, 0.05, 0.1, 0.5]   # default = 0.05

# Ablation 3: N_WARMUP
WARMUP_VARIANTS = [200, 500, 2000, 5000]  # default = 2000

# Ablation 4: L_MAX reward calibration
# Operating latency range is 2–84 ms across all zones.
# L_MAX must be commensurate with that range for 1−lat/L_MAX to carry
# meaningful gradient.  Default = 100 ms (new).  Old thesis value = 500 ms.
LMAX_VARIANTS = [50, 100, 200, 500]       # default = 100

N_CYCLES_ABLATION = 5   # fewer cycles than main benchmark — faster


# ── Shared helpers ────────────────────────────────────────────────────────────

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
    return mod.BanditCBORunner, mod.BanditCBO, mod.QTable


def run_evaluation(
    runner,
    gt_queries: list[dict],
    embeddings: np.ndarray,
    n_cycles: int,
    desc: str = "",
) -> dict:
    """
    Run n_cycles over gt_queries, return per-zone recall + routing stats.
    Returns dict with keys: rare/medium/common → {recall, pre_pct, latency_ms, n}
    """
    import random as _rng
    _rng.seed(RANDOM_SEED)
    shuffled = list(gt_queries) * n_cycles
    _rng.shuffle(shuffled)

    zone_records: dict[str, list] = defaultdict(list)

    for qt in tqdm(shuffled, desc=f"  {desc}", leave=False):
        query_idx = int(qt["query_idx"])
        cand_idxs = np.array(
            [i for i in qt["candidate_idxs"] if i != query_idx], dtype=np.int64
        )
        query_vec = embeddings[query_idx].astype(np.float32)
        result    = runner.query(query_vec, cand_idxs, k=K,
                                 true_selectivity=qt["selectivity"])
        rec       = recall_at_k(result["retrieved"], qt["true_neighbors"], K)
        runner.observe(result, rec)

        zone = qt.get("zone", "?")
        zone_records[zone].append({
            "recall":    rec,
            "arm":       result["arm"],
            "latency_ms":result["latency_ms"],
        })

    out = {}
    for zone, recs in zone_records.items():
        n       = len(recs)
        recalls = [r["recall"] for r in recs]
        pre_pct = sum(1 for r in recs if r["arm"] == "pre") / n
        lats    = [r["latency_ms"] for r in recs]
        sla_ok  = sum(1 for r in recalls if r >= 0.95) / n
        out[zone] = {
            "n":          n,
            "recall":     round(float(np.mean(recalls)), 4),
            "recall_p10": round(float(np.percentile(recalls, 10)), 4),
            "pre_pct":    round(pre_pct, 4),
            "lat_p50_ms": round(float(np.percentile(lats, 50)), 3),
            "sla_pct":    round(sla_ok, 4),
        }
    return out


# ── Ablation 1 — Guardrails ───────────────────────────────────────────────────

def ablation_guardrails(embeddings, index, gt_queries, BanditCBORunner, BanditCBO, QTable):
    print("\n" + "─" * 60)
    print("ABLATION 1 — Guardrails disabled vs enabled")
    print("─" * 60)

    N = len(embeddings)
    results = []

    for variant in GUARDRAIL_VARIANTS:
        label        = variant["label"]
        sigma_lower  = variant["sigma_lower"]
        sigma_upper  = variant["sigma_upper"]

        runner = BanditCBORunner(embeddings, index, N, mode="softmax")
        # Patch guardrail thresholds directly
        runner.bandit.sigma_lower = sigma_lower
        runner.bandit.sigma_upper = sigma_upper
        runner.bandit.qtable.sigma_lower = sigma_lower
        runner.bandit.qtable.sigma_upper = sigma_upper
        # Re-init buckets with patched thresholds
        runner.bandit.qtable._build_uniform_buckets()

        zones_out = run_evaluation(runner, gt_queries, embeddings,
                                   N_CYCLES_ABLATION, desc=label)

        row = {"label": label, "sigma_lower": sigma_lower,
               "sigma_upper": sigma_upper, "zones": zones_out}
        results.append(row)

        rare = zones_out.get("rare", {})
        med  = zones_out.get("medium", {})
        com  = zones_out.get("common", {})
        print(f"\n  {label}")
        print(f"    rare  : recall={rare.get('recall',0):.4f}  pre%={rare.get('pre_pct',0)*100:.0f}%  "
              f"sla={rare.get('sla_pct',0)*100:.1f}%")
        print(f"    medium: recall={med.get('recall',0):.4f}  pre%={med.get('pre_pct',0)*100:.0f}%  "
              f"sla={med.get('sla_pct',0)*100:.1f}%")
        print(f"    common: recall={com.get('recall',0):.4f}  pre%={com.get('pre_pct',0)*100:.0f}%  "
              f"sla={com.get('sla_pct',0)*100:.1f}%")

    return results


def plot_guardrail_ablation(results: list, output_path: Path):
    zones  = ["rare", "medium", "common"]
    labels = [r["label"] for r in results]
    x      = np.arange(len(labels))
    width  = 0.25
    zone_colors = {"rare": "#FF9800", "medium": "#4CAF50", "common": "#9C27B0"}

    fig, axes = plt.subplots(1, 3, figsize=(14, 5))

    metrics = [
        ("recall",  "Mean Recall@10",       "Recall@10"),
        ("pre_pct", "Pre-filter Routing %", "Pre routing (%)"),
        ("sla_pct", "Queries Meeting 95% SLA", "SLA compliance (%)"),
    ]

    for ax, (key, title, ylabel) in zip(axes, metrics):
        for zi, zone in enumerate(zones):
            vals = [r["zones"].get(zone, {}).get(key, 0) * 100
                    for r in results]
            ax.bar(x + zi * width, vals, width,
                   color=zone_colors[zone], alpha=0.8, label=zone.capitalize())

        ax.axhline(95, color="black", lw=1, ls="--", alpha=0.6, label="95% SLA")
        ax.set_title(title, fontsize=11)
        ax.set_ylabel(ylabel, fontsize=10)
        ax.set_xticks(x + width)
        ax.set_xticklabels(labels, rotation=15, ha="right", fontsize=9)
        ax.set_ylim(0, 108)
        ax.legend(fontsize=8)
        ax.grid(True, axis="y", alpha=0.3)

    fig.suptitle("Ablation 1 — Guardrail Variants", fontsize=13, fontweight="bold")
    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Saved → {output_path}")


# ── Ablation 2 — Temperature ──────────────────────────────────────────────────

def ablation_temperature(embeddings, index, gt_queries, BanditCBORunner, BanditCBO, QTable):
    print("\n" + "─" * 60)
    print("ABLATION 2 — Softmax temperature sweep")
    print("─" * 60)

    N = len(embeddings)
    results = []

    for tau in TAU_VARIANTS:
        import bandit_cbo_mod as _mod
        orig_tau = _mod.TAU
        _mod.TAU = tau   # monkey-patch the module-level constant

        runner = BanditCBORunner(embeddings, index, N, mode="softmax")
        zones_out = run_evaluation(runner, gt_queries, embeddings,
                                   N_CYCLES_ABLATION, desc=f"τ={tau}")

        _mod.TAU = orig_tau  # restore

        default_marker = " ← default" if tau == 0.05 else ""
        row = {"tau": tau, "zones": zones_out}
        results.append(row)

        rare = zones_out.get("rare", {})
        med  = zones_out.get("medium", {})
        com  = zones_out.get("common", {})
        print(f"\n  τ={tau}{default_marker}")
        print(f"    rare  : recall={rare.get('recall',0):.4f}  pre%={rare.get('pre_pct',0)*100:.0f}%")
        print(f"    medium: recall={med.get('recall',0):.4f}  pre%={med.get('pre_pct',0)*100:.0f}%")
        print(f"    common: recall={com.get('recall',0):.4f}  pre%={com.get('pre_pct',0)*100:.0f}%")

    return results


def plot_temperature_ablation(results: list, output_path: Path):
    zones       = ["rare", "medium", "common"]
    zone_colors = {"rare": "#FF9800", "medium": "#4CAF50", "common": "#9C27B0"}
    zone_markers= {"rare": "o", "medium": "s", "common": "^"}

    taus = [r["tau"] for r in results]

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    # Left: recall vs tau
    ax = axes[0]
    for zone in zones:
        vals = [r["zones"].get(zone, {}).get("recall", 0) * 100 for r in results]
        ax.plot(taus, vals, color=zone_colors[zone],
                marker=zone_markers[zone], lw=2, ms=7, label=zone.capitalize())
    ax.axhline(95, color="black", lw=1, ls="--", alpha=0.6, label="95% SLA")
    ax.axvline(0.05, color="gray", lw=1, ls=":", alpha=0.7, label="Default τ=0.05")
    ax.set_xlabel("Softmax Temperature (τ)", fontsize=11)
    ax.set_ylabel("Mean Recall@10 (%)", fontsize=11)
    ax.set_title("Recall@10 vs Temperature", fontsize=12)
    ax.set_xscale("log")
    ax.set_xticks(taus)
    ax.xaxis.set_major_formatter(matplotlib.ticker.ScalarFormatter())
    ax.set_ylim(80, 102)
    ax.legend(fontsize=9)
    ax.grid(True, alpha=0.3)

    # Right: pre% vs tau
    ax2 = axes[1]
    for zone in zones:
        vals = [r["zones"].get(zone, {}).get("pre_pct", 0) * 100 for r in results]
        ax2.plot(taus, vals, color=zone_colors[zone],
                 marker=zone_markers[zone], lw=2, ms=7, label=zone.capitalize())
    ax2.axvline(0.05, color="gray", lw=1, ls=":", alpha=0.7, label="Default τ=0.05")
    ax2.set_xlabel("Softmax Temperature (τ)", fontsize=11)
    ax2.set_ylabel("Pre-filter Routing (%)", fontsize=11)
    ax2.set_title("Pre-routing % vs Temperature", fontsize=12)
    ax2.set_xscale("log")
    ax2.set_xticks(taus)
    ax2.xaxis.set_major_formatter(matplotlib.ticker.ScalarFormatter())
    ax2.set_ylim(-5, 105)
    ax2.legend(fontsize=9)
    ax2.grid(True, alpha=0.3)

    fig.suptitle("Ablation 2 — Softmax Temperature Sensitivity", fontsize=13, fontweight="bold")
    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Saved → {output_path}")


# ── Ablation 3 — N_WARMUP ─────────────────────────────────────────────────────

def ablation_warmup(embeddings, index, gt_queries, BanditCBORunner, BanditCBO, QTable):
    print("\n" + "─" * 60)
    print("ABLATION 3 — N_WARMUP sweep (Phase 2 trigger timing)")
    print("─" * 60)

    N = len(embeddings)
    results = []

    for warmup in WARMUP_VARIANTS:
        import bandit_cbo_mod as _mod
        orig_warmup = _mod.N_WARMUP
        _mod.N_WARMUP = warmup

        runner = BanditCBORunner(embeddings, index, N, mode="softmax")
        zones_out = run_evaluation(runner, gt_queries, embeddings,
                                   N_CYCLES_ABLATION, desc=f"warmup={warmup}")
        final_phase = runner.bandit.qtable.phase

        _mod.N_WARMUP = orig_warmup

        default_marker = " ← default" if warmup == 2000 else ""
        row = {"warmup": warmup, "final_phase": final_phase, "zones": zones_out}
        results.append(row)

        rare = zones_out.get("rare", {})
        med  = zones_out.get("medium", {})
        com  = zones_out.get("common", {})
        print(f"\n  N_WARMUP={warmup}{default_marker}  (ended phase {final_phase})")
        print(f"    rare  : recall={rare.get('recall',0):.4f}  pre%={rare.get('pre_pct',0)*100:.0f}%")
        print(f"    medium: recall={med.get('recall',0):.4f}  pre%={med.get('pre_pct',0)*100:.0f}%")
        print(f"    common: recall={com.get('recall',0):.4f}  pre%={com.get('pre_pct',0)*100:.0f}%")

    return results


def plot_warmup_ablation(results: list, output_path: Path):
    zones       = ["rare", "medium", "common"]
    zone_colors = {"rare": "#FF9800", "medium": "#4CAF50", "common": "#9C27B0"}
    zone_markers= {"rare": "o", "medium": "s", "common": "^"}

    warmups = [r["warmup"] for r in results]

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    # Left: recall vs warmup
    ax = axes[0]
    for zone in zones:
        vals = [r["zones"].get(zone, {}).get("recall", 0) * 100 for r in results]
        ax.plot(warmups, vals, color=zone_colors[zone],
                marker=zone_markers[zone], lw=2, ms=7, label=zone.capitalize())
    ax.axhline(95, color="black", lw=1, ls="--", alpha=0.6, label="95% SLA")
    ax.axvline(2000, color="gray", lw=1, ls=":", alpha=0.7, label="Default N_WARMUP=2000")
    ax.set_xlabel("N_WARMUP", fontsize=11)
    ax.set_ylabel("Mean Recall@10 (%)", fontsize=11)
    ax.set_title("Recall@10 vs N_WARMUP", fontsize=12)
    ax.set_ylim(80, 102)
    ax.legend(fontsize=9)
    ax.grid(True, alpha=0.3)

    # Right: pre% vs warmup
    ax2 = axes[1]
    for zone in zones:
        vals = [r["zones"].get(zone, {}).get("pre_pct", 0) * 100 for r in results]
        ax2.plot(warmups, vals, color=zone_colors[zone],
                 marker=zone_markers[zone], lw=2, ms=7, label=zone.capitalize())
    ax2.axvline(2000, color="gray", lw=1, ls=":", alpha=0.7, label="Default N_WARMUP=2000")
    ax2.set_xlabel("N_WARMUP", fontsize=11)
    ax2.set_ylabel("Pre-filter Routing (%)", fontsize=11)
    ax2.set_title("Pre-routing % vs N_WARMUP", fontsize=12)
    ax2.set_ylim(-5, 105)
    ax2.legend(fontsize=9)
    ax2.grid(True, alpha=0.3)

    # Add phase labels
    for ax in axes:
        for r in results:
            x_val = r["warmup"]
            ax.annotate(f"Ph{r['final_phase']}",
                        xy=(x_val, ax.get_ylim()[0] + 3),
                        ha="center", fontsize=8, color="gray")

    fig.suptitle("Ablation 3 — N_WARMUP (Phase 2 trigger timing)", fontsize=13, fontweight="bold")
    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Saved → {output_path}")


# ── Ablation 4 — L_MAX reward calibration ────────────────────────────────────

def ablation_lmax(embeddings, index, gt_queries, BanditCBORunner, BanditCBO, QTable):
    print("\n" + "─" * 60)
    print("ABLATION 4 — L_MAX reward-calibration sweep")
    print("─" * 60)
    print("  Measures how the latency normalization ceiling affects learned routing.")
    print("  reward_lat = 1 − latency / L_MAX_MS")
    print(f"  Operating range: ~2 ms (post/bandit) – ~84 ms (pre common zone)")

    N = len(embeddings)
    results = []

    for lmax in LMAX_VARIANTS:
        import bandit_cbo_mod as _mod
        orig_lmax = _mod.L_MAX_MS
        _mod.L_MAX_MS = float(lmax)

        runner    = BanditCBORunner(embeddings, index, N, mode="softmax")
        zones_out = run_evaluation(runner, gt_queries, embeddings,
                                   N_CYCLES_ABLATION, desc=f"L_MAX={lmax}")

        # Extract medium-zone Q-gap from the learned Q-table to measure
        # decision confidence (|Q_pre − Q_post| in battleground buckets)
        qtable = runner.bandit.qtable
        med_deltas = []
        for i, bkt in enumerate(qtable.buckets):
            lo, hi = bkt
            mid = (lo + hi) / 2
            if SELECTIVITY_RARE_MAX <= mid <= SELECTIVITY_MEDIUM_MAX:
                q   = qtable.Q[i]
                med_deltas.append(abs(q["pre"] - q["post"]))

        mean_med_qdelta = float(np.mean(med_deltas)) if med_deltas else 0.0
        lat_reward_range = round(1.0 - 2.0/lmax - (1.0 - 84.0/lmax), 4)  # range across 2–84ms

        _mod.L_MAX_MS = orig_lmax  # restore

        default_marker = " ← default" if lmax == 100 else ""
        row = {
            "lmax":                lmax,
            "lat_reward_range":    lat_reward_range,
            "mean_med_qdelta":     round(mean_med_qdelta, 4),
            "zones":               zones_out,
        }
        results.append(row)

        rare = zones_out.get("rare",   {})
        med  = zones_out.get("medium", {})
        com  = zones_out.get("common", {})
        print(f"\n  L_MAX={lmax} ms  reward-lat range={lat_reward_range:.3f}"
              f"  med Q-gap={mean_med_qdelta:.3f}{default_marker}")
        print(f"    rare  : recall={rare.get('recall',0):.4f}  pre%={rare.get('pre_pct',0)*100:.0f}%"
              f"  lat={rare.get('lat_p50_ms',0):.1f}ms")
        print(f"    medium: recall={med.get('recall',0):.4f}  pre%={med.get('pre_pct',0)*100:.0f}%"
              f"  lat={med.get('lat_p50_ms',0):.1f}ms")
        print(f"    common: recall={com.get('recall',0):.4f}  pre%={com.get('pre_pct',0)*100:.0f}%"
              f"  lat={com.get('lat_p50_ms',0):.1f}ms")

    return results


def plot_lmax_ablation(results: list, output_path: Path):
    zones        = ["rare", "medium", "common"]
    zone_colors  = {"rare": "#FF9800", "medium": "#4CAF50", "common": "#9C27B0"}
    zone_markers = {"rare": "o",       "medium": "s",       "common": "^"}
    lmax_vals    = [r["lmax"] for r in results]

    fig, axes = plt.subplots(1, 3, figsize=(15, 5))

    # Left: pre-filter routing % vs L_MAX
    ax = axes[0]
    for zone in zones:
        vals = [r["zones"].get(zone, {}).get("pre_pct", 0) * 100 for r in results]
        ax.plot(lmax_vals, vals, color=zone_colors[zone],
                marker=zone_markers[zone], lw=2.5, ms=8, label=zone.capitalize())
    ax.axvline(100, color="gray", lw=1.5, ls=":", alpha=0.7, label="Default L_MAX=100")
    ax.set_xlabel("L_MAX (ms)", fontsize=11)
    ax.set_ylabel("Pre-filter routing (%)", fontsize=11)
    ax.set_title("Pre-routing % vs L_MAX\n(higher = more pre-filter)", fontsize=11)
    ax.set_ylim(-5, 105)
    ax.legend(fontsize=9)
    ax.grid(True, alpha=0.3)

    # Middle: mean latency vs L_MAX
    ax2 = axes[1]
    for zone in zones:
        vals = [r["zones"].get(zone, {}).get("lat_p50_ms", 0) for r in results]
        ax2.plot(lmax_vals, vals, color=zone_colors[zone],
                 marker=zone_markers[zone], lw=2.5, ms=8, label=zone.capitalize())
    ax2.axvline(100, color="gray", lw=1.5, ls=":", alpha=0.7, label="Default L_MAX=100")
    ax2.set_xlabel("L_MAX (ms)", fontsize=11)
    ax2.set_ylabel("Latency p50 (ms)", fontsize=11)
    ax2.set_title("Latency p50 vs L_MAX\n(lower is better)", fontsize=11)
    ax2.set_yscale("log")
    _sfmt2 = matplotlib.ticker.ScalarFormatter()
    _sfmt2.set_scientific(False)
    _sfmt2.set_useOffset(False)
    ax2.yaxis.set_major_formatter(_sfmt2)
    ax2.legend(fontsize=9)
    ax2.grid(True, which="both", alpha=0.3)

    # Right: medium Q-gap and reward-lat range vs L_MAX
    ax3 = axes[2]
    qdelta_vals = [r["mean_med_qdelta"] for r in results]
    rrange_vals = [r["lat_reward_range"] for r in results]
    ax3.plot(lmax_vals, qdelta_vals, color="#2196F3", marker="D",
             lw=2.5, ms=8, label="|Q_pre−Q_post| medium zone")
    ax3_r = ax3.twinx()
    ax3_r.plot(lmax_vals, rrange_vals, color="#F44336", marker="s",
               lw=2, ms=7, ls="--", label="Reward-lat range\n(2–84 ms)")
    ax3.axvline(100, color="gray", lw=1.5, ls=":", alpha=0.7)
    ax3.set_xlabel("L_MAX (ms)", fontsize=11)
    ax3.set_ylabel("|Q_pre − Q_post| (medium)", fontsize=10, color="#2196F3")
    ax3_r.set_ylabel("1−2/L − (1−84/L)", fontsize=10, color="#F44336")
    ax3.set_title("Q-gap & reward gradient vs L_MAX\n(higher gap = more decisive policy)",
                  fontsize=11)
    # Combine legends
    h1, l1 = ax3.get_legend_handles_labels()
    h2, l2 = ax3_r.get_legend_handles_labels()
    ax3.legend(h1 + h2, l1 + l2, fontsize=8, loc="upper right")
    ax3.grid(True, alpha=0.3)

    fig.suptitle("Ablation 4 — L_MAX Reward Calibration: Impact on Routing Policy",
                 fontsize=13, fontweight="bold")
    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Saved → {output_path}")


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    print("=" * 70)
    print("ABLATION STUDY — Guardrails, Temperature, N_WARMUP, L_MAX")
    print("=" * 70)

    print("\nLoading embeddings ...")
    embeddings = np.load(EMBEDDINGS_NPY).astype(np.float32)
    N = len(embeddings)
    print(f"  {N:,} × {embeddings.shape[1]}")

    print("Loading ground truth ...")
    with open(GROUND_TRUTH) as f:
        gt_queries = json.load(f)
    print(f"  {len(gt_queries)} queries")

    print("Loading HNSW index ...")
    index = hnswlib.Index(space="cosine", dim=embeddings.shape[1])
    index.load_index(str(HNSW_INDEX), max_elements=N)
    index.set_ef(HNSW_EF_SEARCH)
    print(f"  Index loaded.")

    BanditCBORunner, BanditCBO, QTable = load_bandit_class()

    all_results = {}

    # ── Ablation 1 ────────────────────────────────────────────────────────────
    guard_results = ablation_guardrails(embeddings, index, gt_queries,
                                        BanditCBORunner, BanditCBO, QTable)
    all_results["guardrail"] = guard_results
    plot_guardrail_ablation(guard_results, PLOTS_DIR / "ablation_guardrail.png")

    # ── Ablation 2 ────────────────────────────────────────────────────────────
    temp_results = ablation_temperature(embeddings, index, gt_queries,
                                        BanditCBORunner, BanditCBO, QTable)
    all_results["temperature"] = temp_results
    plot_temperature_ablation(temp_results, PLOTS_DIR / "ablation_temperature.png")

    # ── Ablation 3 ────────────────────────────────────────────────────────────
    warmup_results = ablation_warmup(embeddings, index, gt_queries,
                                     BanditCBORunner, BanditCBO, QTable)
    all_results["warmup"] = warmup_results
    plot_warmup_ablation(warmup_results, PLOTS_DIR / "ablation_warmup.png")

    # ── Ablation 4 ────────────────────────────────────────────────────────────
    lmax_results = ablation_lmax(embeddings, index, gt_queries,
                                 BanditCBORunner, BanditCBO, QTable)
    all_results["lmax"] = lmax_results
    plot_lmax_ablation(lmax_results, PLOTS_DIR / "ablation_lmax.png")

    # ── Save ──────────────────────────────────────────────────────────────────
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    with open(OUTPUT_JSON, "w") as f:
        json.dump(all_results, f, indent=2)
    print(f"\nSaved JSON → {OUTPUT_JSON}")

    # ── Final summary ─────────────────────────────────────────────────────────
    print("\n" + "=" * 70)
    print("ABLATION SUMMARY")
    print("=" * 70)

    print("\n  Ablation 1 — Guardrail impact on rare zone:")
    for r in guard_results:
        rare = r["zones"].get("rare", {})
        print(f"    {r['label']:25s}  recall={rare.get('recall',0)*100:.1f}%  "
              f"pre%={rare.get('pre_pct',0)*100:.0f}%  "
              f"sla={rare.get('sla_pct',0)*100:.1f}%")

    print("\n  Ablation 2 — Temperature impact on medium zone:")
    for r in temp_results:
        med = r["zones"].get("medium", {})
        dflt = " ←" if r["tau"] == 0.05 else ""
        print(f"    τ={r['tau']:<5}  recall={med.get('recall',0)*100:.1f}%  "
              f"pre%={med.get('pre_pct',0)*100:.0f}%{dflt}")

    print("\n  Ablation 3 — N_WARMUP impact:")
    for r in warmup_results:
        med = r["zones"].get("medium", {})
        dflt = " ←" if r["warmup"] == 2000 else ""
        print(f"    warmup={r['warmup']:<5}  phase={r['final_phase']}  "
              f"medium recall={med.get('recall',0)*100:.1f}%  "
              f"pre%={med.get('pre_pct',0)*100:.0f}%{dflt}")

    print("\n  Ablation 4 — L_MAX reward calibration:")
    print(f"  {'L_MAX':>7}  {'reward range':>14}  {'med Q-gap':>10}  "
          f"{'med lat':>9}  {'med pre%':>9}")
    print("  " + "-" * 60)
    for r in lmax_results:
        med  = r["zones"].get("medium", {})
        dflt = " ←" if r["lmax"] == 100 else ""
        print(f"  {r['lmax']:>7} ms  {r['lat_reward_range']:>14.3f}  "
              f"{r['mean_med_qdelta']:>10.4f}  "
              f"{med.get('lat_p50_ms',0):>8.1f}ms  "
              f"{med.get('pre_pct',0)*100:>8.0f}%{dflt}")

    print("\nDone.")


if __name__ == "__main__":
    main()
