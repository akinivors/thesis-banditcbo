"""
11_convergence.py — Bandit-CBO convergence analysis + Q-table heatmap.

What it does:
    Part A — Convergence curves (from existing bandit_results.json):
        Groups the bandit's query log into time windows (by query_count) and
        plots how recall, routing distribution (pre% vs post%), and latency
        evolve as the bandit learns.  Produces one curve per bandit mode
        (softmax / epsilon_greedy), per zone.

    Part B — Q-table heatmap (re-trains bandit, dumps final state):
        Runs a fresh BanditCBORunner for one full training pass and reads
        the final Q-table (buckets × {pre, post} Q-values, visit counts N).
        Plots as a heatmap showing the learned routing policy.

Run:
    python 11_convergence.py

Prerequisites:
    results/bandit_results.json must exist (produced by 05_bandit_cbo.py).
    Also needs embeddings + HNSW index for Part B.

Output:
    results/plots/convergence_recall.png
    results/plots/convergence_routing.png
    results/plots/qtable_heatmap.png
    results/convergence_summary.json
"""

import json
import sys
import importlib.util
import numpy as np
import pandas as pd
import hnswlib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
from pathlib import Path
from collections import defaultdict
from tqdm import tqdm

from config import (
    EMBEDDINGS_NPY, GROUND_TRUTH, HNSW_INDEX,
    BANDIT_RESULTS, RESULTS_DIR, PLOTS_DIR,
    K, HNSW_EF_SEARCH, RANDOM_SEED,
    SELECTIVITY_RARE_MAX, SELECTIVITY_MEDIUM_MAX,
)

PLOTS_DIR.mkdir(parents=True, exist_ok=True)

# Window size for rolling convergence curves — expressed as number of queries
# 1200 queries = 1 full pass through the GT set
GT_QUERIES = 1200
WINDOW_SIZE = GT_QUERIES   # one window = one epoch


# ─────────────────────────────────────────────────────────────────────────────
# Part A — Convergence from bandit_results.json
# ─────────────────────────────────────────────────────────────────────────────

def load_bandit_results() -> pd.DataFrame:
    if not BANDIT_RESULTS.exists():
        print(f"  ERROR: {BANDIT_RESULTS} not found.")
        print(f"  Run 05_bandit_cbo.py first.")
        sys.exit(1)
    with open(BANDIT_RESULTS) as f:
        data = json.load(f)
    df = pd.DataFrame(data)
    print(f"  {len(df)} bandit result records loaded")
    print(f"  Strategies: {df['strategy'].unique().tolist()}")
    print(f"  Zones:      {df['zone'].unique().tolist()}")
    return df


def assign_window(df: pd.DataFrame, window_size: int) -> pd.DataFrame:
    """
    Assign each record to a learning window (approximate epoch).
    query_count is cumulative across all queries the bandit has seen.
    Window 1 = first WINDOW_SIZE queries, window 2 = next, etc.
    """
    df = df.copy()
    df["window"] = ((df["query_count"] - 1) // window_size + 1).astype(int)
    return df


def compute_convergence(df: pd.DataFrame) -> pd.DataFrame:
    """
    Per (strategy, zone, window): mean recall, pre%, post%, mean latency.
    """
    df = assign_window(df, WINDOW_SIZE)
    rows = []
    for (strategy, zone, window), grp in df.groupby(["strategy", "zone", "window"]):
        pre_pct  = (grp["arm_chosen"] == "pre").mean()
        post_pct = (grp["arm_chosen"] == "post").mean()
        rows.append({
            "strategy":    strategy,
            "zone":        zone,
            "window":      window,
            "recall":      grp["recall"].mean(),
            "pre_pct":     pre_pct,
            "post_pct":    post_pct,
            "latency_ms":  grp["latency_ms"].mean(),
            "n":           len(grp),
        })
    return pd.DataFrame(rows)


def plot_convergence_recall(conv: pd.DataFrame, output_path: Path):
    strategies = [s for s in conv["strategy"].unique()
                  if not s.endswith("_est")]
    zones      = ["rare", "medium", "common"]
    zone_colors= {"rare": "#FF9800", "medium": "#4CAF50", "common": "#9C27B0"}
    mode_ls    = {"bandit_softmax": "-", "bandit_epsilon_greedy": "--"}
    mode_label = {"bandit_softmax": "Softmax", "bandit_epsilon_greedy": "ε-Greedy"}

    fig, axes = plt.subplots(1, 3, figsize=(15, 5), sharey=True)

    for ax, zone in zip(axes, zones):
        zone_data = conv[conv["zone"] == zone]
        for strategy in strategies:
            s_data = zone_data[zone_data["strategy"] == strategy].sort_values("window")
            if s_data.empty:
                continue
            ax.plot(
                s_data["window"], s_data["recall"] * 100,
                color=zone_colors[zone],
                ls=mode_ls.get(strategy, "-"),
                lw=2, ms=6, marker="o",
                label=mode_label.get(strategy, strategy),
            )

        ax.axhline(95, color="black", lw=1.2, ls=":", alpha=0.6, label="95% SLA")
        ax.set_title(f"{zone.capitalize()} zone", fontsize=12)
        ax.set_xlabel("Epoch (1 = 1,200 queries)", fontsize=10)
        ax.grid(True, alpha=0.3)
        ax.set_ylim(50, 102)
        if ax == axes[0]:
            ax.set_ylabel("Mean Recall@10 (%)", fontsize=11)
        ax.legend(fontsize=9)

    fig.suptitle("Bandit-CBO Convergence — Recall@10 per Epoch by Zone",
                 fontsize=13, fontweight="bold")
    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Saved → {output_path}")


def plot_convergence_routing(conv: pd.DataFrame, output_path: Path):
    strategies = [s for s in conv["strategy"].unique()
                  if not s.endswith("_est")]
    zones      = ["rare", "medium", "common"]
    zone_colors= {"rare": "#FF9800", "medium": "#4CAF50", "common": "#9C27B0"}
    mode_ls    = {"bandit_softmax": "-", "bandit_epsilon_greedy": "--"}
    mode_label = {"bandit_softmax": "Softmax", "bandit_epsilon_greedy": "ε-Greedy"}

    fig, axes = plt.subplots(1, 3, figsize=(15, 5), sharey=True)

    for ax, zone in zip(axes, zones):
        zone_data = conv[conv["zone"] == zone]
        for strategy in strategies:
            s_data = zone_data[zone_data["strategy"] == strategy].sort_values("window")
            if s_data.empty:
                continue
            ax.plot(
                s_data["window"], s_data["pre_pct"] * 100,
                color=zone_colors[zone],
                ls=mode_ls.get(strategy, "-"),
                lw=2, ms=6, marker="o",
                label=f"{mode_label.get(strategy, strategy)} pre%",
            )

        ax.set_title(f"{zone.capitalize()} zone", fontsize=12)
        ax.set_xlabel("Epoch (1 = 1,200 queries)", fontsize=10)
        ax.grid(True, alpha=0.3)
        ax.set_ylim(-5, 105)
        if ax == axes[0]:
            ax.set_ylabel("Pre-filter routing (%)", fontsize=11)
        ax.axhline(100, color="gray", lw=0.8, ls=":", alpha=0.5)
        ax.axhline(0,   color="gray", lw=0.8, ls=":", alpha=0.5)
        ax.legend(fontsize=9)

    fig.suptitle("Bandit-CBO Convergence — Pre-filter Routing % per Epoch by Zone",
                 fontsize=13, fontweight="bold")
    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Saved → {output_path}")


# ─────────────────────────────────────────────────────────────────────────────
# Part B — Q-table heatmap (re-train and dump)
# ─────────────────────────────────────────────────────────────────────────────

def load_bandit_runner():
    """Import BanditCBORunner from 05_bandit_cbo.py via importlib."""
    script_path = Path(__file__).parent / "05_bandit_cbo.py"
    spec = importlib.util.spec_from_file_location("bandit_cbo_mod", script_path)
    mod  = importlib.util.module_from_spec(spec)
    sys.modules["bandit_cbo_mod"] = mod
    spec.loader.exec_module(mod)
    return mod.BanditCBORunner


def train_and_dump_qtable(
    embeddings: np.ndarray,
    index: hnswlib.Index,
    gt_queries: list[dict],
    mode: str = "softmax",
    n_cycles: int = 10,
) -> dict:
    """
    Train a fresh BanditCBORunner for n_cycles and return Q-table state.
    """
    BanditCBORunner = load_bandit_runner()
    N = len(embeddings)
    runner = BanditCBORunner(embeddings, index, N, mode=mode)

    import random as _random
    _random.seed(RANDOM_SEED)
    shuffled = list(gt_queries) * n_cycles
    _random.shuffle(shuffled)

    for qt in tqdm(shuffled, desc=f"  Training bandit ({mode})", leave=False):
        query_idx = int(qt["query_idx"])
        cand_idxs = np.array(
            [i for i in qt["candidate_idxs"] if i != query_idx], dtype=np.int64
        )
        query_vec = embeddings[query_idx].astype(np.float32)
        result    = runner.query(query_vec, cand_idxs, k=K,
                                 true_selectivity=qt["selectivity"])
        # Compute recall
        true_set  = set(qt["true_neighbors"][:K])
        rec       = sum(1 for r in result["retrieved"] if r in true_set) / \
                    min(K, len(true_set)) if true_set else 0.0
        runner.observe(result, rec)

    # Dump Q-table
    qt_obj   = runner.bandit.qtable
    buckets  = qt_obj.buckets
    Q        = qt_obj.Q
    N_visits = qt_obj.N
    phase    = qt_obj.phase

    return {
        "mode":    mode,
        "phase":   phase,
        "n_cycles": n_cycles,
        "buckets": [
            {
                "lo":    round(lo, 5),
                "hi":    round(hi, 5),
                "mid":   round((lo + hi) / 2, 5),
                "Q_pre": round(Q[i]["pre"],  4),
                "Q_post":round(Q[i]["post"], 4),
                "delta": round(abs(Q[i]["pre"] - Q[i]["post"]), 4),
                "N":     int(N_visits[i]),
                "preferred_arm": "pre" if Q[i]["pre"] >= Q[i]["post"] else "post",
            }
            for i, (lo, hi) in enumerate(buckets)
        ],
    }


def plot_qtable_heatmap(qtable_data: dict, output_path: Path):
    buckets = qtable_data["buckets"]
    mode    = qtable_data["mode"]
    phase   = qtable_data["phase"]

    # Only show buckets with at least 1 visit (observed)
    obs = [b for b in buckets if b["N"] > 0]
    if not obs:
        print("  No observed buckets — skipping heatmap.")
        return

    mids     = [b["mid"] * 100 for b in obs]  # selectivity in %
    Q_pre    = [b["Q_pre"]    for b in obs]
    Q_post   = [b["Q_post"]   for b in obs]
    N_visits = [b["N"]        for b in obs]
    labels   = [b["preferred_arm"] for b in obs]

    fig, axes = plt.subplots(3, 1, figsize=(12, 9),
                             gridspec_kw={"height_ratios": [3, 3, 1]})

    x = np.arange(len(obs))
    widths = [(b["hi"] - b["lo"]) * 100 for b in obs]

    # ── Panel 1: Q-values ─────────────────────────────────────────────────────
    ax = axes[0]
    ax.bar(x - 0.2, Q_pre,  0.4, color="#2196F3", alpha=0.8, label="Q(pre)")
    ax.bar(x + 0.2, Q_post, 0.4, color="#F44336", alpha=0.8, label="Q(post)")
    ax.axhline(0.95, color="black", lw=1, ls="--", alpha=0.5, label="R_TARGET=0.95")
    ax.set_ylabel("Q-value", fontsize=10)
    ax.set_title(f"Q-table at Convergence — Bandit-CBO ({mode}, Phase {phase})",
                 fontsize=12, fontweight="bold")
    ax.legend(fontsize=9)
    ax.set_xticks(x)
    ax.set_xticklabels([f"{m:.2f}%" for m in mids], rotation=45, fontsize=7)
    ax.grid(True, axis="y", alpha=0.3)
    ax.set_ylim(0, 1.05)

    # ── Panel 2: Q-delta (decision confidence) ────────────────────────────────
    ax2 = axes[1]
    delta = [abs(b["Q_pre"] - b["Q_post"]) for b in obs]
    colors = ["#2196F3" if b["preferred_arm"] == "pre" else "#F44336" for b in obs]
    ax2.bar(x, delta, color=colors, alpha=0.8)
    ax2.set_ylabel("|Q_pre − Q_post|", fontsize=10)
    ax2.set_title("Decision Confidence (higher = more decisive routing)", fontsize=11)
    ax2.set_xticks(x)
    ax2.set_xticklabels([f"{m:.2f}%" for m in mids], rotation=45, fontsize=7)
    ax2.grid(True, axis="y", alpha=0.3)

    # ── Panel 3: Visit counts ─────────────────────────────────────────────────
    ax3 = axes[2]
    ax3.bar(x, N_visits, color="gray", alpha=0.7)
    ax3.set_ylabel("N visits", fontsize=10)
    ax3.set_xticks(x)
    ax3.set_xticklabels([f"{m:.2f}%" for m in mids], rotation=45, fontsize=7)
    ax3.grid(True, axis="y", alpha=0.3)

    # Shared x-label
    axes[2].set_xlabel("Bucket midpoint (selectivity %)", fontsize=10)

    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Saved → {output_path}")


# ─────────────────────────────────────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────────────────────────────────────

def main():
    print("=" * 70)
    print("CONVERGENCE ANALYSIS — Learning curves + Q-table heatmap")
    print("=" * 70)

    # ── Part A ─────────────────────────────────────────────────────────────────
    print("\n[Part A] Loading bandit results ...")
    df = load_bandit_results()

    # Filter to oracle-selectivity runs only (not _est variants)
    df_oracle = df[~df["strategy"].str.endswith("_est")].copy()
    print(f"  Oracle-selectivity records: {len(df_oracle)}")

    print("\nComputing convergence metrics ...")
    conv = compute_convergence(df_oracle)
    n_windows = conv["window"].max()
    print(f"  {n_windows} windows (epochs) detected")

    print("\nPlotting recall convergence curves ...")
    plot_convergence_recall(conv, PLOTS_DIR / "convergence_recall.png")

    print("Plotting routing convergence curves ...")
    plot_convergence_routing(conv, PLOTS_DIR / "convergence_routing.png")

    # ── Console summary ────────────────────────────────────────────────────────
    print("\n" + "=" * 70)
    print("CONVERGENCE SUMMARY")
    print("=" * 70)
    for strategy in sorted(df_oracle["strategy"].unique()):
        s_conv = conv[conv["strategy"] == strategy]
        print(f"\n  {strategy}:")
        first_w = s_conv[s_conv["window"] == s_conv["window"].min()]
        last_w  = s_conv[s_conv["window"] == s_conv["window"].max()]
        for zone in ["rare", "medium", "common"]:
            f_row = first_w[first_w["zone"] == zone]
            l_row = last_w[last_w["zone"] == zone]
            if f_row.empty or l_row.empty:
                continue
            f_rec   = f_row["recall"].values[0]
            l_rec   = l_row["recall"].values[0]
            f_pre   = f_row["pre_pct"].values[0]
            l_pre   = l_row["pre_pct"].values[0]
            delta_r = l_rec - f_rec
            print(f"    {zone:8s}: recall {f_rec*100:.1f}% → {l_rec*100:.1f}%  "
                  f"({delta_r*100:+.1f}pp)  |  "
                  f"pre% {f_pre*100:.0f}% → {l_pre*100:.0f}%")

    # ── Part B ─────────────────────────────────────────────────────────────────
    print("\n[Part B] Training fresh bandit for Q-table dump ...")
    print("Loading embeddings ...")
    embeddings = np.load(EMBEDDINGS_NPY).astype(np.float32)
    N = len(embeddings)
    print(f"  {N:,} × {embeddings.shape[1]}")

    print("Loading ground truth ...")
    with open(GROUND_TRUTH) as f:
        gt_queries = json.load(f)

    print("Loading HNSW index ...")
    index = hnswlib.Index(space="cosine", dim=embeddings.shape[1])
    index.load_index(str(HNSW_INDEX), max_elements=N)
    index.set_ef(HNSW_EF_SEARCH)

    all_qtables = {}
    for mode in ["softmax", "epsilon_greedy"]:
        print(f"\nTraining {mode} for 10 cycles ...")
        qtable_data = train_and_dump_qtable(embeddings, index, gt_queries,
                                            mode=mode, n_cycles=10)
        all_qtables[mode] = qtable_data

        n_obs = sum(1 for b in qtable_data["buckets"] if b["N"] > 0)
        n_pre = sum(1 for b in qtable_data["buckets"]
                    if b["N"] > 0 and b["preferred_arm"] == "pre")
        print(f"  Phase: {qtable_data['phase']}  |  "
              f"{len(qtable_data['buckets'])} buckets  |  "
              f"{n_obs} observed  |  {n_pre} prefer pre  |  "
              f"{n_obs - n_pre} prefer post")

        out_path = PLOTS_DIR / f"qtable_heatmap_{mode}.png"
        print(f"Plotting Q-table heatmap ({mode}) ...")
        plot_qtable_heatmap(qtable_data, out_path)

    # ── Save summary JSON ──────────────────────────────────────────────────────
    conv_records = conv.to_dict(orient="records")
    summary = {
        "convergence": conv_records,
        "qtables":     all_qtables,
    }
    out_json = RESULTS_DIR / "convergence_summary.json"
    with open(out_json, "w") as f:
        json.dump(summary, f, indent=2)
    print(f"\nSaved JSON → {out_json}")
    print("\nDone.")


if __name__ == "__main__":
    main()
