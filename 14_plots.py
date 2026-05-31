"""
14_plots.py — Consolidated thesis figure generation.

Loads all previously computed result JSONs and produces publication-quality
figures.  Each figure is self-contained and thesis-ready.

Figures produced:
  fig1_strategy_overview.png    — Recall × latency for all strategies, by zone
  fig2_selectivity_spectrum.png — Pre vs Post crossover (latency + recall panels)
  fig3_ef_pareto.png            — HNSW efSearch QPS/Recall Pareto frontier
  fig4_convergence.png          — Bandit learning curves (recall + routing per epoch)
  fig5_qtable.png               — Learned Q-table at convergence (softmax)
  fig6_ablation.png             — All three ablations in one figure
  fig7_estimator.png            — Oracle vs reservoir estimator comparison
  fig8_zone_breakdown.png       — Per-zone recall + latency breakdown, all strategies

Run:
    python 14_plots.py

Prerequisites:
    All prior scripts (04 → 13) must have run.

Output:
    results/plots/thesis/fig1_strategy_overview.png
    results/plots/thesis/fig2_selectivity_spectrum.png
    ...
"""

import json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import matplotlib.gridspec as gridspec
from pathlib import Path
from collections import defaultdict

from config import (
    RESULTS_DIR, PLOTS_DIR,
    BASELINE_RESULTS, BANDIT_RESULTS, FULL_RESULTS,
    SELECTIVITY_RARE_MAX, SELECTIVITY_MEDIUM_MAX,
)

THESIS_DIR = PLOTS_DIR / "thesis"
THESIS_DIR.mkdir(parents=True, exist_ok=True)

# ── Consistent style ──────────────────────────────────────────────────────────
STRATEGY_COLORS = {
    "pre_filter":             "#2196F3",   # blue
    "post_filter":            "#F44336",   # red
    "bitmap":                 "#FF9800",   # orange
    "bandit_softmax":         "#4CAF50",   # green
    "bandit_epsilon_greedy":  "#9C27B0",   # purple
    "bandit_softmax_est":     "#009688",   # teal
}
STRATEGY_LABELS = {
    "pre_filter":             "Pre-filter",
    "post_filter":            "Post-filter",
    "bitmap":                 "Bitmap",
    "bandit_softmax":         "Bandit (Softmax)",
    "bandit_epsilon_greedy":  "Bandit (ε-Greedy)",
    "bandit_softmax_est":     "Bandit (Softmax, Estimator)",
}
ZONE_COLORS  = {"rare": "#FF9800", "medium": "#4CAF50", "common": "#9C27B0"}
ZONE_MARKERS = {"rare": "o",       "medium": "s",       "common": "^"}

plt.rcParams.update({
    "font.size":        11,
    "axes.titlesize":   12,
    "axes.labelsize":   11,
    "legend.fontsize":   9,
    "figure.dpi":       150,
})


def load_json(path: Path) -> dict | list | None:
    if not path.exists():
        print(f"  ⚠️  Missing: {path.name} — skipping related figures")
        return None
    with open(path) as f:
        return json.load(f)


def save(fig, name: str):
    out = THESIS_DIR / name
    fig.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  ✓  {out.name}")


# ─────────────────────────────────────────────────────────────────────────────
# Fig 1 — Strategy overview: recall × latency scatter, all strategies
# ─────────────────────────────────────────────────────────────────────────────

def fig1_strategy_overview(full_results):
    if full_results is None:
        return
    print("Fig 1: Strategy overview …")

    # full_results is a list of per-query records
    records = full_results if isinstance(full_results, list) else full_results.get("records", [])

    # Aggregate per (strategy, zone)
    agg: dict[tuple, dict] = defaultdict(lambda: {"recalls": [], "lats": []})
    for r in records:
        strategy = r.get("strategy", "")
        zone     = r.get("zone", "")
        if strategy.endswith("_est"):
            continue
        agg[(strategy, zone)]["recalls"].append(r.get("recall", 0))
        agg[(strategy, zone)]["lats"].append(r.get("latency_ms", 0))

    strategies = ["pre_filter", "post_filter", "bitmap",
                  "bandit_softmax", "bandit_epsilon_greedy"]
    zones      = ["rare", "medium", "common"]

    fig, axes = plt.subplots(1, 3, figsize=(15, 5), sharey=True)

    for ax, zone in zip(axes, zones):
        handles = []
        for strategy in strategies:
            key = (strategy, zone)
            if key not in agg or not agg[key]["recalls"]:
                continue
            mean_rec = np.mean(agg[key]["recalls"]) * 100
            p50_lat  = np.percentile(agg[key]["lats"], 50)
            sc = ax.scatter(
                p50_lat, mean_rec,
                color=STRATEGY_COLORS.get(strategy, "gray"),
                s=140, zorder=5,
                marker={"pre_filter": "o", "post_filter": "s", "bitmap": "^",
                        "bandit_softmax": "D", "bandit_epsilon_greedy": "P"}.get(strategy, "o"),
                label=STRATEGY_LABELS.get(strategy, strategy),
            )
            handles.append(sc)

        ax.axhline(95, color="black", lw=1.2, ls="--", alpha=0.6, label="95% SLA")
        ax.set_title(f"{zone.capitalize()} zone\n(sel "
                     + ("< 3%" if zone == "rare" else
                        "3–17%" if zone == "medium" else "> 17%") + ")",
                     fontsize=12)
        ax.set_xlabel("Latency p50 (ms)", fontsize=11)
        ax.set_xscale("log")
        # Force explicit tick positions + clean "N ms" labels, no scientific notation
        ax.set_xticks([0.1, 0.5, 1, 2, 5, 10, 20, 50, 100])
        ax.xaxis.set_major_formatter(mticker.FuncFormatter(
            lambda v, _: (f"{v:.0f} ms" if v >= 1 else f"{v:.1f} ms")
        ))
        ax.xaxis.set_minor_formatter(mticker.NullFormatter())
        ax.tick_params(axis="x", which="major", labelsize=8.5)
        ax.grid(True, which="both", alpha=0.3)
        ax.set_ylim(70, 102)
        ax.legend(fontsize=8, loc="lower right")

    axes[0].set_ylabel("Mean Recall@10 (%)", fontsize=11)
    fig.suptitle("Strategy Comparison: Recall@10 vs Latency p50 by Zone",
                 fontsize=13, fontweight="bold")
    plt.tight_layout()
    save(fig, "fig1_strategy_overview.png")


# ─────────────────────────────────────────────────────────────────────────────
# Fig 2 — Selectivity spectrum: crossover plot
# ─────────────────────────────────────────────────────────────────────────────

def fig2_selectivity_spectrum(spectrum):
    if spectrum is None:
        return
    print("Fig 2: Selectivity spectrum …")

    records = spectrum["records"]
    sels    = [r["actual_selectivity"] * 100 for r in records]
    pre_lat = [r["pre_lat_p50_ms"]  for r in records]
    post_lat= [r["post_lat_p50_ms"] for r in records]
    pre_rec = [r["pre_recall"]  * 100 for r in records]
    post_rec= [r["post_recall"] * 100 for r in records]
    xover   = (spectrum.get("crossover_selectivity") or 0) * 100

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 8), sharex=True)

    # Shade zones
    for ax in (ax1, ax2):
        ax.axvspan(min(sels)*0.5, SELECTIVITY_RARE_MAX*100,
                   alpha=0.07, color="#FF9800", label="Rare (<3%)")
        ax.axvspan(SELECTIVITY_RARE_MAX*100, SELECTIVITY_MEDIUM_MAX*100,
                   alpha=0.07, color="#4CAF50", label="Medium (3-17%)")
        ax.axvspan(SELECTIVITY_MEDIUM_MAX*100, max(sels)*1.1,
                   alpha=0.07, color="#9C27B0", label="Common (>17%)")

    ax1.plot(sels, pre_lat,  "o-", color="#2196F3", lw=2.5, ms=7, label="Pre-filter p50")
    ax1.plot(sels, post_lat, "s-", color="#F44336", lw=2.5, ms=7, label="Post-filter p50")
    if xover:
        ax1.axvline(xover, color="black", lw=1.5, ls="--", alpha=0.7)
        ax1.text(xover * 1.05, ax1.get_ylim()[1] if ax1.get_ylim()[1] > 0 else 10,
                 f"Crossover\n{xover:.2f}%", fontsize=9, va="top")
    ax1.set_ylabel("Latency p50 (ms)", fontsize=11)
    ax1.set_yscale("log")
    ax1.yaxis.set_major_formatter(mticker.ScalarFormatter())
    ax1.legend(loc="upper left", ncol=3)
    ax1.grid(True, which="both", alpha=0.3)
    ax1.set_title("Pre-filter vs Post-filter: Latency and Recall@10 vs Selectivity",
                  fontsize=13, fontweight="bold")

    ax2.plot(sels, pre_rec,  "o-", color="#2196F3", lw=2.5, ms=7, label="Pre-filter")
    ax2.plot(sels, post_rec, "s-", color="#F44336", lw=2.5, ms=7, label="Post-filter")
    ax2.axhline(95, color="black", lw=1.2, ls=":", alpha=0.8, label="95% SLA")
    if xover:
        ax2.axvline(xover, color="black", lw=1.5, ls="--", alpha=0.7)
    ax2.set_xlabel("Filter Selectivity (%)", fontsize=11)
    ax2.set_ylabel("Recall@10 (%)", fontsize=11)
    ax2.set_ylim(0, 105)
    ax2.legend(loc="lower right")
    ax2.grid(True, alpha=0.3)

    ax2.set_xscale("log")
    ax1.set_xscale("log")
    tick_vals = [0.1, 0.5, 1, 3, 5, 10, 20, 30]
    for ax in (ax1, ax2):
        ax.set_xticks(tick_vals)
        ax.xaxis.set_major_formatter(
            mticker.FuncFormatter(lambda v, _: f"{v:.0f}%" if v >= 1 else f"{v:.1f}%")
        )

    plt.tight_layout()
    save(fig, "fig2_selectivity_spectrum.png")


# ─────────────────────────────────────────────────────────────────────────────
# Fig 3 — EF sweep: Pareto frontier
# ─────────────────────────────────────────────────────────────────────────────

def fig3_ef_pareto(ef_data):
    if ef_data is None:
        return
    print("Fig 3: EF Pareto …")

    records   = ef_data["records"]
    ef_vals   = sorted(set(r["ef"] for r in records))
    zones     = ["rare", "medium", "common"]

    fig, axes = plt.subplots(1, 2, figsize=(13, 5))

    # Left: QPS vs Recall scatter (Pareto)
    ax = axes[0]
    for zone in zones:
        z_recs = sorted([r for r in records if r["zone"] == zone], key=lambda r: r["ef"])
        xs = [r["recall"] * 100 for r in z_recs]
        ys = [r["qps"]          for r in z_recs]
        ax.plot(xs, ys, color=ZONE_COLORS[zone], marker=ZONE_MARKERS[zone],
                lw=2, ms=8, label=zone.capitalize())
        if zone == "common":
            for r in z_recs:
                ax.annotate(f"ef={r['ef']}", (r["recall"]*100, r["qps"]),
                            textcoords="offset points", xytext=(4, 3), fontsize=8)

    ax.axvline(95, color="black", lw=1.2, ls="--", alpha=0.6, label="95% SLA")
    ax.set_xlabel("Recall@10 (%)", fontsize=11)
    ax.set_ylabel("QPS (single-thread)", fontsize=11)
    ax.set_title("QPS vs Recall@10 — HNSW Pareto Frontier\n(Post-filter, by zone)", fontsize=12)
    ax.legend()
    ax.grid(True, alpha=0.3)

    # Right: Recall vs ef curves
    ax2 = axes[1]
    for zone in zones:
        z_recs  = sorted([r for r in records if r["zone"] == zone], key=lambda r: r["ef"])
        ef_x    = [r["ef"]      for r in z_recs]
        rec_y   = [r["recall"] * 100 for r in z_recs]
        ax2.plot(ef_x, rec_y, color=ZONE_COLORS[zone], marker=ZONE_MARKERS[zone],
                 lw=2, ms=8, label=zone.capitalize())

    ax2.axhline(95, color="black", lw=1.2, ls="--", alpha=0.6, label="95% SLA")
    ax2.axvline(128, color="gray", lw=1.5, ls=":", alpha=0.7, label="ef=128 (chosen)")
    ax2.set_xlabel("efSearch", fontsize=11)
    ax2.set_ylabel("Recall@10 (%)", fontsize=11)
    ax2.set_title("Recall@10 vs efSearch by Zone", fontsize=12)
    ax2.set_xscale("log", base=2)
    ax2.set_xticks(ef_vals)
    ax2.xaxis.set_major_formatter(mticker.ScalarFormatter())
    ax2.set_ylim(50, 103)
    ax2.legend()
    ax2.grid(True, alpha=0.3)

    fig.suptitle("HNSW efSearch Sweep: QPS–Recall Tradeoff", fontsize=13, fontweight="bold")
    plt.tight_layout()
    save(fig, "fig3_ef_pareto.png")


# ─────────────────────────────────────────────────────────────────────────────
# Fig 4 — Convergence: recall + routing per epoch
# ─────────────────────────────────────────────────────────────────────────────

def fig4_convergence(conv_data):
    if conv_data is None:
        return
    print("Fig 4: Convergence curves …")

    conv_records = conv_data.get("convergence", [])
    if not conv_records:
        print("  No convergence records — skipping")
        return

    import pandas as pd
    conv = pd.DataFrame(conv_records)
    strategies = [s for s in conv["strategy"].unique() if not s.endswith("_est")]
    zones      = ["rare", "medium", "common"]
    mode_ls    = {"bandit_softmax": "-", "bandit_epsilon_greedy": "--"}
    mode_lbl   = {"bandit_softmax": "Softmax", "bandit_epsilon_greedy": "ε-Greedy"}

    fig, axes = plt.subplots(2, 3, figsize=(15, 9), sharey="row")

    for col, zone in enumerate(zones):
        zone_data = conv[conv["zone"] == zone]

        # Row 0: recall
        ax = axes[0][col]
        for strategy in strategies:
            s = zone_data[zone_data["strategy"] == strategy].sort_values("window")
            if s.empty:
                continue
            ax.plot(s["window"], s["recall"] * 100,
                    color=ZONE_COLORS[zone], ls=mode_ls.get(strategy, "-"),
                    lw=2.2, ms=6, marker="o", label=mode_lbl.get(strategy, strategy))
        ax.axhline(95, color="black", lw=1, ls=":", alpha=0.6)
        ax.set_title(f"{zone.capitalize()} zone", fontsize=12)
        # Tight y-axis so small recall drift is visible
        ax.set_ylim(97, 101.5)
        ax.grid(True, alpha=0.3)
        if col == 0:
            ax.set_ylabel("Recall@10 (%)", fontsize=11)
        ax.legend()

        # Row 1: pre routing %
        ax2 = axes[1][col]
        pre_pct_all = []
        for strategy in strategies:
            s = zone_data[zone_data["strategy"] == strategy].sort_values("window")
            if s.empty:
                continue
            ax2.plot(s["window"], s["pre_pct"] * 100,
                     color=ZONE_COLORS[zone], ls=mode_ls.get(strategy, "-"),
                     lw=2.2, ms=6, marker="o", label=mode_lbl.get(strategy, strategy))
            pre_pct_all.extend((s["pre_pct"] * 100).tolist())
        ax2.set_xlabel("Epoch (1,200 queries each)", fontsize=10)
        # Adaptive y-axis: zoom in if values stay in a narrow band
        if pre_pct_all:
            lo = max(0, min(pre_pct_all) - 10)
            hi = min(105, max(pre_pct_all) + 10)
        else:
            lo, hi = -5, 105
        ax2.set_ylim(lo, hi)
        ax2.grid(True, alpha=0.3)
        if col == 0:
            ax2.set_ylabel("Pre-filter routing (%)", fontsize=11)
        ax2.legend()

    fig.suptitle("Bandit-CBO Convergence — Recall@10 and Routing per Epoch by Zone",
                 fontsize=13, fontweight="bold")
    plt.tight_layout()
    save(fig, "fig4_convergence.png")


# ─────────────────────────────────────────────────────────────────────────────
# Fig 5 — Q-table heatmap (softmax at convergence)
# ─────────────────────────────────────────────────────────────────────────────

def fig5_qtable(conv_data):
    if conv_data is None:
        return
    print("Fig 5: Q-table heatmap …")

    qtables = conv_data.get("qtables", {})
    qtable  = qtables.get("softmax")
    if qtable is None:
        print("  No softmax Q-table data — skipping")
        return

    buckets = [b for b in qtable["buckets"] if b["N"] > 0]
    if not buckets:
        return

    mids    = [b["mid"] * 100    for b in buckets]
    Q_pre   = [b["Q_pre"]        for b in buckets]
    Q_post  = [b["Q_post"]       for b in buckets]
    delta   = [b["delta"]        for b in buckets]
    N_vis   = [b["N"]            for b in buckets]
    arms    = [b["preferred_arm"] for b in buckets]
    colors  = ["#2196F3" if a == "pre" else "#F44336" for a in arms]

    x = np.arange(len(buckets))
    fig = plt.figure(figsize=(13, 9))
    gs  = gridspec.GridSpec(3, 1, figure=fig, hspace=0.45,
                            height_ratios=[4, 3, 2])

    # Panel 1: Q-values
    ax1 = fig.add_subplot(gs[0])
    ax1.bar(x - 0.22, Q_pre,  0.42, color="#2196F3", alpha=0.85, label="Q(pre)")
    ax1.bar(x + 0.22, Q_post, 0.42, color="#F44336", alpha=0.85, label="Q(post)")
    ax1.axhline(0.95, color="black", lw=1.2, ls="--", alpha=0.5, label="R_TARGET = 0.95")

    # Zone shading on x-axis
    rare_end = next((i for i, b in enumerate(buckets)
                     if b["mid"] > SELECTIVITY_RARE_MAX), len(buckets))
    med_end  = next((i for i, b in enumerate(buckets)
                     if b["mid"] > SELECTIVITY_MEDIUM_MAX), len(buckets))
    ax1.axvspan(-0.5,       rare_end - 0.5, alpha=0.07, color="#FF9800", label="Rare zone")
    ax1.axvspan(rare_end - 0.5, med_end - 0.5,  alpha=0.07, color="#4CAF50", label="Medium zone")
    ax1.axvspan(med_end - 0.5,  len(buckets),    alpha=0.07, color="#9C27B0", label="Common zone")

    ax1.set_ylabel("Q-value", fontsize=11)
    ax1.set_ylim(0, 1.08)
    ax1.set_title(f"Learned Q-Table at Convergence — Bandit-CBO Softmax "
                  f"(Phase {qtable['phase']}, {qtable['n_cycles']} training cycles)",
                  fontsize=12, fontweight="bold")
    ax1.set_xticks(x)
    ax1.set_xticklabels([f"{m:.2f}%" for m in mids], rotation=40, fontsize=8)
    ax1.legend(ncol=3, fontsize=9)
    ax1.grid(True, axis="y", alpha=0.3)

    # Panel 2: Decision confidence
    ax2 = fig.add_subplot(gs[1])
    bars = ax2.bar(x, delta, color=colors, alpha=0.85)
    ax2.axvspan(-0.5, rare_end - 0.5, alpha=0.07, color="#FF9800")
    ax2.axvspan(rare_end - 0.5, med_end - 0.5, alpha=0.07, color="#4CAF50")
    ax2.axvspan(med_end - 0.5, len(buckets),   alpha=0.07, color="#9C27B0")
    ax2.set_ylabel("|Q_pre − Q_post|", fontsize=10)
    ax2.set_title("Decision Confidence (blue = prefer pre, red = prefer post)", fontsize=11)
    ax2.set_xticks(x)
    ax2.set_xticklabels([f"{m:.2f}%" for m in mids], rotation=40, fontsize=8)
    ax2.grid(True, axis="y", alpha=0.3)

    # Panel 3: Visit counts
    ax3 = fig.add_subplot(gs[2])
    ax3.bar(x, N_vis, color="steelblue", alpha=0.6)
    ax3.axvspan(-0.5, rare_end - 0.5, alpha=0.07, color="#FF9800")
    ax3.axvspan(rare_end - 0.5, med_end - 0.5, alpha=0.07, color="#4CAF50")
    ax3.axvspan(med_end - 0.5, len(buckets),   alpha=0.07, color="#9C27B0")
    ax3.set_ylabel("Visit count", fontsize=10)
    ax3.set_xlabel("Bucket midpoint (selectivity %)", fontsize=10)
    ax3.set_xticks(x)
    ax3.set_xticklabels([f"{m:.2f}%" for m in mids], rotation=40, fontsize=8)
    ax3.grid(True, axis="y", alpha=0.3)

    save(fig, "fig5_qtable.png")


# ─────────────────────────────────────────────────────────────────────────────
# Fig 6 — Ablation summary (all 3 in one figure)
# ─────────────────────────────────────────────────────────────────────────────

def fig6_ablation(abl_data):
    if abl_data is None:
        return
    print("Fig 6: Ablation summary …")

    zones       = ["rare", "medium", "common"]
    x           = np.arange(len(zones))
    zone_labels = [z.capitalize() for z in zones]

    lmax_data = abl_data.get("lmax", [])
    n_rows    = 4 if lmax_data else 3
    fig, axes = plt.subplots(n_rows, 2, figsize=(13, 5 * n_rows))
    fig.suptitle("Ablation Study: Guardrails, Temperature, N_WARMUP, L_MAX",
                 fontsize=14, fontweight="bold")

    # ── Row 0: Guardrails ─────────────────────────────────────────────────────
    guard = abl_data.get("guardrail", [])
    for col, (metric, ylabel, scale) in enumerate([
        ("recall",  "Recall@10 (%)", 100),
        ("sla_pct", "SLA compliance (%)", 100),
    ]):
        ax = axes[0][col]
        w  = 0.25
        for vi, variant in enumerate(guard):
            vals = [variant["zones"].get(z, {}).get(metric, 0) * scale for z in zones]
            ax.bar(x + (vi - 1) * w, vals, w,
                   color=[ZONE_COLORS[z] for z in zones],
                   alpha=1.0 - vi * 0.25,
                   label=variant["label"])
        if metric == "recall":
            ax.set_ylim(97, 100.5)
        else:
            ax.set_ylim(93, 100.5)
        ax.axhline(95, color="black", lw=1, ls="--", alpha=0.5)
        ax.set_xticks(x)
        ax.set_xticklabels(zone_labels)
        ax.set_ylabel(ylabel, fontsize=10)
        ax.set_title(f"Ablation 1 — Guardrails: {ylabel}", fontsize=11)
        ax.legend(fontsize=8)
        ax.grid(True, axis="y", alpha=0.3)

    # ── Row 1: Temperature ────────────────────────────────────────────────────
    temp = abl_data.get("temperature", [])
    taus = [r["tau"] for r in temp]
    for col, (metric, ylabel, scale, ylim) in enumerate([
        ("recall",  "Recall@10 (%)", 100, (98.5, 100.2)),
        ("pre_pct", "Pre-filter (%)", 100, (-5, 105)),
    ]):
        ax = axes[1][col]
        for zone in zones:
            vals = [r["zones"].get(zone, {}).get(metric, 0) * scale for r in temp]
            ax.plot(taus, vals, color=ZONE_COLORS[zone],
                    marker=ZONE_MARKERS[zone], lw=2, ms=7, label=zone.capitalize())
        if metric == "recall":
            ax.axhline(95, color="black", lw=1, ls="--", alpha=0.5)
        ax.axvline(0.05, color="gray", lw=1.2, ls=":", alpha=0.7, label="Default τ=0.05")
        ax.set_xscale("log")
        ax.set_xticks(taus)
        ax.xaxis.set_major_formatter(mticker.ScalarFormatter())
        ax.set_xlabel("Softmax Temperature (τ)", fontsize=10)
        ax.set_ylabel(ylabel, fontsize=10)
        ax.set_ylim(*ylim)
        ax.set_title(f"Ablation 2 — Temperature: {ylabel}", fontsize=11)
        ax.legend(fontsize=8)
        ax.grid(True, alpha=0.3)

    # ── Row 2: N_WARMUP ───────────────────────────────────────────────────────
    warmup = abl_data.get("warmup", [])
    wvals  = [r["warmup"] for r in warmup]
    for col, (metric, ylabel, scale, ylim) in enumerate([
        ("recall",  "Recall@10 (%)", 100, (98.5, 100.2)),
        ("pre_pct", "Pre-filter (%)", 100, (-5, 105)),
    ]):
        ax = axes[2][col]
        for zone in zones:
            vals = [r["zones"].get(zone, {}).get(metric, 0) * scale for r in warmup]
            ax.plot(wvals, vals, color=ZONE_COLORS[zone],
                    marker=ZONE_MARKERS[zone], lw=2, ms=7, label=zone.capitalize())
        if metric == "recall":
            ax.axhline(95, color="black", lw=1, ls="--", alpha=0.5)
        ax.axvline(2000, color="gray", lw=1.2, ls=":", alpha=0.7, label="Default 2000")
        ax.set_xlabel("N_WARMUP", fontsize=10)
        ax.set_ylabel(ylabel, fontsize=10)
        ax.set_ylim(*ylim)
        ax.set_title(f"Ablation 3 — N_WARMUP: {ylabel}", fontsize=11)
        ax.legend(fontsize=8)
        ax.grid(True, alpha=0.3)

    # ── Row 3: L_MAX reward calibration ──────────────────────────────────────
    if lmax_data:
        lmax_vals = [r["lmax"] for r in lmax_data]
        for col, (metric, ylabel, scale, ylim) in enumerate([
            ("lat_p50_ms", "Latency p50 (ms)",   1,   None),
            ("pre_pct",    "Pre-filter (%)",      100, (-5, 105)),
        ]):
            ax = axes[3][col]
            for zone in zones:
                vals = [r["zones"].get(zone, {}).get(metric, 0) * scale
                        for r in lmax_data]
                ax.plot(lmax_vals, vals, color=ZONE_COLORS[zone],
                        marker=ZONE_MARKERS[zone], lw=2, ms=7, label=zone.capitalize())

            ax.axvline(100, color="gray", lw=1.2, ls=":", alpha=0.7,
                       label="Default L_MAX=100")
            ax.set_xlabel("L_MAX (ms)", fontsize=10)
            ax.set_ylabel(ylabel, fontsize=10)
            if ylim:
                ax.set_ylim(*ylim)
            else:
                # log scale for latency
                ax.set_yscale("log")
                _sfmt = mticker.ScalarFormatter()
                _sfmt.set_scientific(False)
                _sfmt.set_useOffset(False)
                ax.yaxis.set_major_formatter(_sfmt)
            ax.set_title(f"Ablation 4 — L_MAX: {ylabel}", fontsize=11)
            ax.legend(fontsize=8)
            ax.grid(True, alpha=0.3)

    plt.tight_layout()
    save(fig, "fig6_ablation.png")


# ─────────────────────────────────────────────────────────────────────────────
# Fig 7 — Estimator: oracle vs reservoir, cold vs warm
# ─────────────────────────────────────────────────────────────────────────────

def fig7_estimator(est_data):
    if est_data is None:
        return
    print("Fig 7: Estimator comparison …")

    zones      = ["rare", "medium", "common"]
    x          = np.arange(len(zones))
    acc        = est_data.get("accuracy_summary", {})
    cw         = est_data.get("cold_vs_warm", {})
    oracle     = est_data.get("oracle_stats", {})
    estimator  = est_data.get("estimator_stats", {})

    fig, axes = plt.subplots(2, 3, figsize=(15, 9))
    fig.suptitle("Selectivity Estimator — Accuracy and Production Impact",
                 fontsize=13, fontweight="bold")

    # Row 0: Accuracy metrics
    # Panel 0,0: MAE by zone
    ax = axes[0][0]
    maes  = [acc.get(z, {}).get("mae_pct", 0) for z in zones]
    bars  = ax.bar(x, maes, color=[ZONE_COLORS[z] for z in zones], alpha=0.85)
    for bar, v in zip(bars, maes):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01,
                f"{v:.2f}%", ha="center", fontsize=9)
    ax.set_xticks(x)
    ax.set_xticklabels([z.capitalize() for z in zones])
    ax.set_ylabel("MAE (selectivity pp)", fontsize=10)
    ax.set_title("Estimator MAE by Zone", fontsize=11)
    ax.grid(True, axis="y", alpha=0.3)

    # Panel 0,1: Zone classification accuracy
    ax2 = axes[0][1]
    zaccs = [acc.get(z, {}).get("zone_accuracy", 0) * 100 for z in zones]
    bars2 = ax2.bar(x, zaccs, color=[ZONE_COLORS[z] for z in zones], alpha=0.85)
    for bar, v in zip(bars2, zaccs):
        ax2.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.3,
                 f"{v:.1f}%", ha="center", fontsize=9)
    ax2.axhline(100, color="gray", lw=0.8, ls=":", alpha=0.5)
    ax2.set_xticks(x)
    ax2.set_xticklabels([z.capitalize() for z in zones])
    ax2.set_ylabel("Zone classification accuracy (%)", fontsize=10)
    ax2.set_title("Zone Accuracy by Zone", fontsize=11)
    ax2.set_ylim(0, 108)
    ax2.grid(True, axis="y", alpha=0.3)

    # Panel 0,2: Cold vs Warm zone accuracy
    ax3 = axes[0][2]
    cold_acc = cw.get("cold", {}).get("zone_accuracy", 0) * 100
    warm_acc = cw.get("warm", {}).get("zone_accuracy", 0) * 100
    cold_rec = cw.get("cold", {}).get("recall", 0) * 100
    warm_rec = cw.get("warm", {}).get("recall", 0) * 100
    bars_cw = ax3.bar([0, 1], [cold_acc, warm_acc], color=["#FF9800", "#4CAF50"],
                      alpha=0.85, width=0.5)
    for bar, v in zip(bars_cw, [cold_acc, warm_acc]):
        ax3.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.3,
                 f"{v:.1f}%", ha="center", fontsize=9, color="black")
    ax3_r = ax3.twinx()
    ax3_r.plot([0, 1], [cold_rec, warm_rec], "ko--", ms=8, lw=2, label="Recall@10")
    for xi, rv in zip([0, 1], [cold_rec, warm_rec]):
        ax3_r.annotate(f"{rv:.2f}%", (xi, rv),
                       textcoords="offset points", xytext=(8, 4), fontsize=8.5)
    ax3_r.set_ylabel("Recall@10 (%) — right axis", fontsize=10)
    ax3_r.set_ylim(95, 100.5)
    ax3_r.legend(loc="lower right", fontsize=8)
    ax3.set_xticks([0, 1])
    ax3.set_xticklabels(["Cold\n(epoch 1)", "Warm\n(epochs 2–10)"])
    ax3.set_ylabel("Zone accuracy (%) — left axis", fontsize=10)
    ax3.set_title("Cold vs Warm Estimator\n(bars = zone acc, line = recall)", fontsize=11)
    ax3.set_ylim(80, 102)
    ax3.grid(True, axis="y", alpha=0.3)

    # Row 1: Production impact (oracle vs estimator)
    metrics_row1 = [
        ("recall",   "Recall@10 (%)",       100, (97.5, 100.5)),
        ("pre_pct",  "Pre-filter %",         100, (-5, 105)),
        ("lat_p50_ms","Latency p50 (ms)",    1,   None),
    ]
    for col, (metric, ylabel, scale, ylim) in enumerate(metrics_row1):
        ax = axes[1][col]
        w  = 0.35
        oracle_vals = [oracle.get(z, {}).get(metric, 0) * scale for z in zones]
        est_vals    = [estimator.get(z, {}).get(metric, 0) * scale for z in zones]
        ax.bar(x - w/2, oracle_vals, w,
               color=[ZONE_COLORS[z] for z in zones], alpha=0.9, label="Oracle")
        ax.bar(x + w/2, est_vals, w,
               color=[ZONE_COLORS[z] for z in zones], alpha=0.45, label="Estimator")
        if metric == "recall":
            ax.axhline(95, color="black", lw=1, ls="--", alpha=0.5)
        if ylim:
            ax.set_ylim(*ylim)
        ax.set_xticks(x)
        ax.set_xticklabels([z.capitalize() for z in zones])
        ax.set_ylabel(ylabel, fontsize=10)
        ax.set_title(f"Oracle vs Estimator: {ylabel}", fontsize=11)
        ax.legend(fontsize=9)
        ax.grid(True, axis="y", alpha=0.3)

    plt.tight_layout()
    save(fig, "fig7_estimator.png")


# ─────────────────────────────────────────────────────────────────────────────
# Fig 8 — Zone breakdown: all strategies side-by-side
# ─────────────────────────────────────────────────────────────────────────────

def fig8_zone_breakdown(full_results):
    if full_results is None:
        return
    print("Fig 8: Zone breakdown …")

    records = full_results if isinstance(full_results, list) else full_results.get("records", [])
    strategies = ["pre_filter", "post_filter", "bitmap",
                  "bandit_softmax", "bandit_epsilon_greedy"]
    zones = ["rare", "medium", "common"]

    agg: dict[tuple, dict] = defaultdict(lambda: {"recalls": [], "lats": []})
    for r in records:
        s = r.get("strategy", "")
        z = r.get("zone", "")
        if s in strategies:
            agg[(s, z)]["recalls"].append(r.get("recall", 0))
            agg[(s, z)]["lats"].append(r.get("latency_ms", 0))

    x = np.arange(len(strategies))
    labels = [STRATEGY_LABELS.get(s, s) for s in strategies]
    colors = [STRATEGY_COLORS.get(s, "gray") for s in strategies]

    # No shared y-axis: recall rows share naturally via ylim(70,102),
    # latency rows use log scale so each zone's axis is independent.
    fig, axes = plt.subplots(2, 3, figsize=(16, 9))
    fig.suptitle("Per-Zone Performance Breakdown — All Strategies",
                 fontsize=13, fontweight="bold")

    for col, zone in enumerate(zones):
        recalls = [np.mean(agg[(s, zone)]["recalls"]) * 100
                   if agg[(s, zone)]["recalls"] else 0 for s in strategies]
        lats    = [np.percentile(agg[(s, zone)]["lats"], 50)
                   if agg[(s, zone)]["lats"] else 0 for s in strategies]

        # Recall
        ax = axes[0][col]
        bars = ax.bar(x, recalls, color=colors, alpha=0.85)
        ax.axhline(95, color="black", lw=1.2, ls="--", alpha=0.6, label="95% SLA")
        ax.set_title(f"{zone.capitalize()} zone", fontsize=12)
        ax.set_xticks(x)
        ax.set_xticklabels(labels, rotation=30, ha="right", fontsize=8.5)
        ax.set_ylim(70, 102)
        ax.grid(True, axis="y", alpha=0.3)
        if col == 0:
            ax.set_ylabel("Mean Recall@10 (%)", fontsize=11)

        for bar, v in zip(bars, recalls):
            ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.2,
                    f"{v:.1f}%", ha="center", fontsize=7.5)

        # Latency — log scale so the ~80ms pre-filter bar doesn't dwarf the others
        ax2 = axes[1][col]
        # Use log scale; add 0.01 floor so zero-height bars still render
        lats_safe = [max(v, 0.05) for v in lats]
        bars2 = ax2.bar(x, lats_safe, color=colors, alpha=0.85)
        ax2.set_yscale("log")
        # Use ScalarFormatter to suppress N×10^k notation on log scale
        _sfmt = mticker.ScalarFormatter()
        _sfmt.set_scientific(False)
        _sfmt.set_useOffset(False)
        ax2.yaxis.set_major_formatter(_sfmt)
        ax2.yaxis.set_minor_formatter(mticker.NullFormatter())
        ax2.set_xticks(x)
        ax2.set_xticklabels(labels, rotation=30, ha="right", fontsize=8.5)
        ax2.grid(True, which="both", axis="y", alpha=0.3)
        if col == 0:
            ax2.set_ylabel("Latency p50 (ms) — log scale", fontsize=11)

        for bar, v in zip(bars2, lats):
            ax2.text(bar.get_x() + bar.get_width()/2,
                     bar.get_height() * 1.15,
                     f"{v:.1f}", ha="center", fontsize=7.5)

    plt.tight_layout()
    save(fig, "fig8_zone_breakdown.png")


# ─────────────────────────────────────────────────────────────────────────────
# Fig 9 — Router comparison: static threshold vs bandit
# ─────────────────────────────────────────────────────────────────────────────

def fig9_router_comparison(router_data):
    if router_data is None:
        return
    print("Fig 9: Router comparison …")

    theta_sweep    = router_data.get("threshold_sweep", {})
    policies_lmax  = router_data.get("policies_by_lmax", {})
    opt_theta      = router_data.get("optimal_theta_by_lmax", {})

    if not theta_sweep:
        print("  No threshold sweep data — skipping")
        return

    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    fig.suptitle("Router Comparison: Static Threshold vs Bandit (Offline Replay)",
                 fontsize=13, fontweight="bold")

    lmax_styles = {
        "500": ("--", "#F44336", "L_MAX=500 ms (original)"),
        "100": ("-",  "#2196F3", "L_MAX=100 ms (corrected)"),
    }

    # ── Left: Reward vs θ ─────────────────────────────────────────────────────
    ax = axes[0]
    for lmax_str, (ls, col, lbl) in lmax_styles.items():
        records = theta_sweep.get(lmax_str, [])
        if not records:
            continue
        thetas  = [r["theta"] * 100 for r in records]
        rewards = [r["reward"] for r in records]
        ax.plot(thetas, rewards, ls=ls, color=col, lw=2, label=lbl)
        best_t = float(opt_theta.get(lmax_str, 0)) * 100
        best_r = max(rewards)
        ax.axvline(best_t, color=col, lw=1.2, ls=":", alpha=0.6,
                   label=f"θ*={best_t:.1f}% ({lmax_str}ms)")
    ax.set_xscale("log")
    ax.set_xticks([0.1, 0.5, 1, 3, 10, 20])
    ax.xaxis.set_major_formatter(
        mticker.FuncFormatter(lambda v, _: f"{v:.0f}%" if v >= 1 else f"{v:.1f}%"))
    ax.set_xlabel("Threshold θ (selectivity)", fontsize=11)
    ax.set_ylabel("Mean reward", fontsize=11)
    ax.set_title("Reward vs Static Threshold θ\n(both L_MAX values)", fontsize=11)
    ax.legend(fontsize=8)
    ax.grid(True, which="both", alpha=0.3)

    # ── Middle: Latency vs θ ──────────────────────────────────────────────────
    ax2 = axes[1]
    for lmax_str, (ls, col, lbl) in lmax_styles.items():
        records = theta_sweep.get(lmax_str, [])
        if not records:
            continue
        thetas = [r["theta"] * 100 for r in records]
        lats   = [r["lat_mean"]    for r in records]
        ax2.plot(thetas, lats, ls=ls, color=col, lw=2, label=lbl)
    ax2.set_xscale("log")
    ax2.set_xticks([0.1, 0.5, 1, 3, 10, 20])
    ax2.xaxis.set_major_formatter(
        mticker.FuncFormatter(lambda v, _: f"{v:.0f}%" if v >= 1 else f"{v:.1f}%"))
    ax2.set_xlabel("Threshold θ (selectivity)", fontsize=11)
    ax2.set_ylabel("Mean latency (ms)", fontsize=11)
    ax2.set_title("Latency vs Static Threshold θ", fontsize=11)
    ax2.legend(fontsize=8)
    ax2.grid(True, which="both", alpha=0.3)

    # ── Right: Reward gradient illustration ───────────────────────────────────
    ax3 = axes[2]
    lat_range = np.linspace(1, 100, 200)
    for lmax_str, (ls, col, lbl) in lmax_styles.items():
        lmax = float(lmax_str)
        rew  = np.maximum(0, 1.0 - lat_range / lmax)
        ax3.plot(lat_range, rew, ls=ls, color=col, lw=2.5, label=lbl)
    ax3.axvspan(2, 84, alpha=0.12, color="steelblue",
                label="Operating range\n(2–84 ms)")
    ax3.set_xlabel("Latency (ms)", fontsize=11)
    ax3.set_ylabel("Reward term  1 − lat / L_MAX", fontsize=11)
    ax3.set_title("Reward Gradient:\nL_MAX=500 compresses the signal",
                  fontsize=11)
    ax3.legend(fontsize=8)
    ax3.grid(True, alpha=0.3)
    # Annotate the range at each L_MAX
    for lmax_str, (ls, col, lbl) in lmax_styles.items():
        lmax = float(lmax_str)
        r_lo = max(0, 1.0 - 84 / lmax)
        r_hi = max(0, 1.0 -  2 / lmax)
        ax3.annotate(f"Δ={r_hi - r_lo:.3f}",
                     xy=(43, (r_lo + r_hi) / 2),
                     fontsize=9, color=col,
                     ha="center", va="center",
                     bbox=dict(boxstyle="round,pad=0.2", fc="white", alpha=0.7))

    plt.tight_layout()
    save(fig, "fig9_router_comparison.png")


# ─────────────────────────────────────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────────────────────────────────────

def main():
    print("=" * 70)
    print("THESIS PLOTS — Consolidated figure generation")
    print("=" * 70)
    print(f"\nOutput directory: {THESIS_DIR}\n")

    # Load all result JSONs
    full_results = load_json(FULL_RESULTS)
    spectrum     = load_json(RESULTS_DIR / "selectivity_spectrum.json")
    ef_data      = load_json(RESULTS_DIR / "ef_sweep.json")
    conv_data    = load_json(RESULTS_DIR / "convergence_summary.json")
    abl_data     = load_json(RESULTS_DIR / "ablation_results.json")
    est_data     = load_json(RESULTS_DIR / "estimator_eval.json")
    router_data  = load_json(RESULTS_DIR / "router_comparison.json")

    print()
    fig1_strategy_overview(full_results)
    fig2_selectivity_spectrum(spectrum)
    fig3_ef_pareto(ef_data)
    fig4_convergence(conv_data)
    fig5_qtable(conv_data)
    fig6_ablation(abl_data)
    fig7_estimator(est_data)
    fig8_zone_breakdown(full_results)
    fig9_router_comparison(router_data)

    print(f"\n{'=' * 70}")
    print(f"All figures saved to: {THESIS_DIR}")
    plots = sorted(THESIS_DIR.glob("fig*.png"))
    print(f"{'=' * 70}")
    for p in plots:
        size_kb = p.stat().st_size // 1024
        print(f"  {p.name:<40}  {size_kb:>5} KB")
    print(f"\nTotal: {len(plots)} figures")
    print("\nDone.")


if __name__ == "__main__":
    main()
