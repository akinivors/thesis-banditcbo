"""
10_ef_sweep.py — efSearch QPS/Recall Pareto curve for HNSW post-filter.

What it does:
    Sweeps efSearch over EF_SWEEP = [16, 32, 64, 128, 256, 512] and measures,
    at each ef value, the post-filter recall@10 and queries-per-second (QPS)
    across all three selectivity zones.

    This produces the classic HNSW Pareto-frontier plot and justifies the
    ef=128 configuration used throughout the project.

    Key questions answered:
      1. What recall does ef=128 actually buy?  What does ef=64 cost?
      2. Is there a "knee" in the QPS-recall curve where more ef gives
         diminishing recall gains?
      3. Does the optimal ef differ across selectivity zones?

Run:
    python 10_ef_sweep.py

Prerequisites:
    01 → 03 must have run (embeddings, HNSW index, ground truth).

Output:
    results/ef_sweep.json
    results/plots/ef_sweep.png
"""

import json
import time
import numpy as np
import pandas as pd
import faiss
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
from pathlib import Path
from collections import defaultdict

from config import (
    EMBEDDINGS_NPY, METADATA_CSV, GROUND_TRUTH, HNSW_INDEX,
    RESULTS_DIR, PLOTS_DIR,
    K, EF_SWEEP, RANDOM_SEED,
    SELECTIVITY_RARE_MAX, SELECTIVITY_MEDIUM_MAX,
)

PLOTS_DIR.mkdir(parents=True, exist_ok=True)
OUTPUT_JSON = RESULTS_DIR / "ef_sweep.json"
OUTPUT_PNG  = PLOTS_DIR   / "ef_sweep.png"

N_QUERIES_PER_EF   = 100    # queries per (ef, zone) cell — enough for stable QPS
RANDOM_SEED_EF     = RANDOM_SEED + 77

np.random.seed(RANDOM_SEED_EF)


# ── Helpers ───────────────────────────────────────────────────────────────────

def recall_at_k(retrieved: list[int], true_neighbors: list[int], k: int) -> float:
    if not true_neighbors:
        return 0.0
    true_set = set(true_neighbors[:k])
    hit = sum(1 for r in retrieved[:k] if r in true_set)
    return hit / min(k, len(true_set))


def run_post_filter_ef(
    index,
    query_vec: np.ndarray,
    cand_set: set,
    k: int,
    ef: int,
) -> tuple[list[int], float]:
    """Post-filter with a specific ef value.  Returns (retrieved, latency_ms)."""
    N = index.ntotal
    search_k = min(ef, N)
    params = faiss.SearchParametersHNSW()
    params.efSearch = ef
    qv = np.ascontiguousarray(query_vec.reshape(1, -1).astype(np.float32))
    t0 = time.perf_counter()
    D, I = index.search(qv, search_k, params=params)
    t1 = time.perf_counter()
    retrieved = [int(i) for i in I[0] if i >= 0 and int(i) in cand_set][:k]
    latency   = (t1 - t0) * 1000.0
    return retrieved, latency


def sample_by_zone(gt_queries: list[dict], n: int, zone: str) -> list[dict]:
    pool = [q for q in gt_queries if q.get("zone") == zone]
    if not pool:
        return []
    idxs = np.random.choice(len(pool), min(n, len(pool)), replace=False)
    return [pool[i] for i in idxs]


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    print("=" * 70)
    print("EF SWEEP — HNSW post-filter QPS/Recall Pareto curve")
    print("=" * 70)

    # ── Load ──────────────────────────────────────────────────────────────────
    print("\nLoading embeddings ...")
    embeddings = np.load(EMBEDDINGS_NPY).astype(np.float32)
    N = len(embeddings)
    print(f"  {N:,} × {embeddings.shape[1]}")

    print("Loading ground truth ...")
    with open(GROUND_TRUTH) as f:
        gt_queries = json.load(f)
    print(f"  {len(gt_queries)} queries")

    zone_counts = defaultdict(int)
    for q in gt_queries:
        zone_counts[q.get("zone", "?")] += 1
    print(f"  Zone breakdown: {dict(zone_counts)}")

    print("Loading FAISS HNSW index ...")
    index = faiss.read_index(str(HNSW_INDEX))
    print(f"  Index loaded. ntotal={index.ntotal:,}")

    # ── Sample queries per zone ────────────────────────────────────────────────
    zones = ["rare", "medium", "common"]
    zone_queries = {z: sample_by_zone(gt_queries, N_QUERIES_PER_EF, z) for z in zones}
    for z, qs in zone_queries.items():
        print(f"  {z:6s}: {len(qs)} queries sampled")

    # ── Sweep ef ──────────────────────────────────────────────────────────────
    print(f"\nSweeping ef = {EF_SWEEP} ...")
    print(f"  {'ef':>5}  {'zone':>8}  {'recall':>8}  {'lat_p50':>9}  {'qps':>9}")
    print("  " + "-" * 50)

    all_records = []

    for ef in EF_SWEEP:
        for zone in zones:
            qs = zone_queries[zone]
            if not qs:
                continue

            recalls, latencies = [], []

            for q in qs:
                query_idx = int(q["query_idx"])
                cand_idxs = np.array(
                    [i for i in q["candidate_idxs"] if i != query_idx],
                    dtype=np.int64,
                )
                cand_set  = set(cand_idxs.tolist())
                query_vec = embeddings[query_idx].astype(np.float32)
                true_nbrs = q["true_neighbors"]

                retrieved, lat = run_post_filter_ef(index, query_vec, cand_set, K, ef)
                recalls.append(recall_at_k(retrieved, true_nbrs, K))
                latencies.append(lat)

            mean_recall  = float(np.mean(recalls))
            lat_p50      = float(np.percentile(latencies, 50))
            lat_p95      = float(np.percentile(latencies, 95))
            lat_mean     = float(np.mean(latencies))
            qps          = 1000.0 / lat_mean   # single-thread QPS

            rec = {
                "ef":          ef,
                "zone":        zone,
                "n_queries":   len(qs),
                "recall":      round(mean_recall, 4),
                "lat_p50_ms":  round(lat_p50, 3),
                "lat_p95_ms":  round(lat_p95, 3),
                "lat_mean_ms": round(lat_mean, 3),
                "qps":         round(qps, 1),
            }
            all_records.append(rec)

            print(f"  {ef:>5}  {zone:>8}  {mean_recall:>8.4f}  "
                  f"{lat_p50:>8.2f}ms  {qps:>8.0f}")

        print()  # blank line between ef blocks

    # ── Save JSON ──────────────────────────────────────────────────────────────
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    with open(OUTPUT_JSON, "w") as f:
        json.dump({"ef_sweep": EF_SWEEP, "k": K,
                   "n_queries_per_ef": N_QUERIES_PER_EF,
                   "records": all_records}, f, indent=2)
    print(f"Saved JSON → {OUTPUT_JSON}")

    # ── Summary table ──────────────────────────────────────────────────────────
    print("\n" + "=" * 70)
    print("EF SWEEP SUMMARY — all zones combined (macro-average)")
    print("=" * 70)
    by_ef: dict[int, list] = defaultdict(list)
    for r in all_records:
        by_ef[r["ef"]].append(r)

    print(f"\n  {'ef':>5}  {'recall':>8}  {'lat_p50':>9}  {'qps':>9}  {'vs ef=128':>12}")
    print("  " + "-" * 55)
    baseline_qps = None
    baseline_rec = None
    for ef in EF_SWEEP:
        recs = by_ef[ef]
        avg_recall = float(np.mean([r["recall"] for r in recs]))
        avg_lat    = float(np.mean([r["lat_p50_ms"] for r in recs]))
        avg_qps    = float(np.mean([r["qps"] for r in recs]))
        if ef == 128:
            baseline_qps = avg_qps
            baseline_rec = avg_recall
        rel_qps = f"{avg_qps / baseline_qps:.2f}x" if baseline_qps else "─"
        marker  = " ← chosen" if ef == 128 else ""
        print(f"  {ef:>5}  {avg_recall:>8.4f}  {avg_lat:>8.2f}ms  "
              f"{avg_qps:>8.0f}  {rel_qps:>12}{marker}")

    # ── Plot ──────────────────────────────────────────────────────────────────
    print("\nGenerating plot ...")

    zone_colors  = {"rare": "#FF9800", "medium": "#4CAF50", "common": "#9C27B0"}
    zone_markers = {"rare": "o",       "medium": "s",       "common": "^"}

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    # ── Left: QPS vs Recall scatter (Pareto frontier) ─────────────────────────
    ax = axes[0]
    for zone in zones:
        z_recs = [r for r in all_records if r["zone"] == zone]
        xs = [r["recall"] * 100 for r in z_recs]
        ys = [r["qps"]          for r in z_recs]
        ax.plot(xs, ys,
                color=zone_colors[zone],
                marker=zone_markers[zone],
                lw=1.5, ms=7,
                label=zone.capitalize())
        # Annotate ef values on the common zone curve
        if zone == "common":
            for r in z_recs:
                ax.annotate(f"ef={r['ef']}",
                            (r["recall"] * 100, r["qps"]),
                            textcoords="offset points", xytext=(4, 4),
                            fontsize=7, color="gray")

    ax.axvline(95, color="black", lw=1.2, ls="--", alpha=0.6, label="95% recall SLA")
    ax.axvline(baseline_rec * 100 if baseline_rec else 95,
               color="blue", lw=1.2, ls=":", alpha=0.5, label="ef=128 recall")
    ax.set_xlabel("Recall@10 (%)", fontsize=11)
    ax.set_ylabel("QPS (single-thread)", fontsize=11)
    ax.set_title("QPS vs Recall@10 Pareto Curve\n(Post-filter, by zone)", fontsize=12)
    ax.legend(fontsize=9)
    ax.grid(True, alpha=0.3)

    # ── Right: Recall vs ef, one line per zone ────────────────────────────────
    ax2 = axes[1]
    for zone in zones:
        z_recs  = sorted([r for r in all_records if r["zone"] == zone],
                         key=lambda r: r["ef"])
        ef_vals = [r["ef"]      for r in z_recs]
        rec_vals= [r["recall"] * 100 for r in z_recs]
        ax2.plot(ef_vals, rec_vals,
                 color=zone_colors[zone],
                 marker=zone_markers[zone],
                 lw=2, ms=7,
                 label=zone.capitalize())

    ax2.axhline(95, color="black", lw=1.2, ls="--", alpha=0.6, label="95% SLA")
    ax2.axvline(128, color="blue", lw=1.2, ls=":", alpha=0.6, label="ef=128")
    ax2.set_xlabel("efSearch", fontsize=11)
    ax2.set_ylabel("Recall@10 (%)", fontsize=11)
    ax2.set_title("Recall@10 vs efSearch\n(Post-filter, by zone)", fontsize=12)
    ax2.set_xscale("log", base=2)
    ax2.set_xticks(EF_SWEEP)
    ax2.xaxis.set_major_formatter(mticker.ScalarFormatter())
    ax2.set_ylim(0, 102)
    ax2.legend(fontsize=9)
    ax2.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(OUTPUT_PNG, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Saved plot  → {OUTPUT_PNG}")
    print("\nDone.")


if __name__ == "__main__":
    main()
