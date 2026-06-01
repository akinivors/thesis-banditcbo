"""
09_selectivity_spectrum.py — Selectivity crossover analysis.

What it does:
    Sweeps filter selectivity from 0.1% to 30% and measures, at each point:
      • bitmap_pre_filter : HNSW search with FAISS IDSelectorBitmap C-level mask
                            — constrained to candidate nodes, approximate, HNSW-based
      • post_filter       : HNSW search then filter — fast, recall degrades at low sel
      • bandit_cbo        : learned routing (after warm training) — best of both

    Produces the "crossover plot": the selectivity value at which bitmap-pre-filter
    latency overtakes post-filter latency, and the corresponding recall drop
    that post-filter suffers at low selectivity.

    Both strategies use the same FAISS IndexHNSWFlat, making the comparison
    methodologically symmetric (filter-in-graph vs filter-after-graph).

    This is the primary thesis visualization that motivates the bandit.

Run:
    python 09_selectivity_spectrum.py

Prerequisites:
    01 → 05 must have run. Uses embeddings, FAISS HNSW index, and existing ground truth.

Output:
    results/selectivity_spectrum.json    — raw numbers
    results/plots/selectivity_spectrum.png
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
    RESULTS_DIR, PLOTS_DIR, DATA_DIR,
    K, EF_QUALITY, EF_MAX, RANDOM_SEED,
    SELECTIVITY_SWEEP,
    SELECTIVITY_RARE_MAX, SELECTIVITY_MEDIUM_MAX,
)

PLOTS_DIR.mkdir(parents=True, exist_ok=True)
OUTPUT_JSON = RESULTS_DIR / "selectivity_spectrum.json"
OUTPUT_PNG  = PLOTS_DIR   / "selectivity_spectrum.png"

# Queries per selectivity point — enough for stable estimates
N_QUERIES_PER_POINT = 50
RANDOM_SEED_SPEC    = RANDOM_SEED + 99

np.random.seed(RANDOM_SEED_SPEC)


# ── FAISS helpers ─────────────────────────────────────────────────────────────

def _compute_ef(selectivity: float, k: int) -> int:
    """Inflated efSearch: max(EF_QUALITY, ceil(3k/sel)), capped at EF_MAX."""
    sel = max(selectivity, 1e-6)
    return min(max(EF_QUALITY, int(3.0 * k / sel)), EF_MAX)


def _build_bitmap(candidate_idxs: np.ndarray, N: int) -> np.ndarray:
    """LSB-first byte-packed bitmap matching FAISS IDSelectorBitmap convention."""
    bool_mask = np.zeros(N, dtype=np.uint8)
    bool_mask[candidate_idxs] = 1
    return np.packbits(bool_mask, bitorder='little')


# ── Strategy implementations ──────────────────────────────────────────────────

def run_bitmap_pre_filter(index, query_vec, cand_idxs, k, selectivity):
    """HNSW + FAISS IDSelectorBitmap — filter-in-graph, C-level, no Python callbacks."""
    N = index.ntotal
    bm = _build_bitmap(cand_idxs, N)
    sel_obj = faiss.IDSelectorBitmap(N, faiss.swig_ptr(bm))
    ef = _compute_ef(selectivity, k)
    params = faiss.SearchParametersHNSW()
    params.efSearch = ef
    params.sel = sel_obj
    qv = np.ascontiguousarray(query_vec.reshape(1, -1).astype(np.float32))
    t0 = time.perf_counter()
    D, I = index.search(qv, k, params=params)
    t1 = time.perf_counter()
    retrieved = [int(i) for i in I[0] if i >= 0]
    return retrieved, (t1 - t0) * 1000.0


def run_post_filter(index, query_vec, cand_set, k, selectivity):
    """HNSW unrestricted, keep only results in cand_set."""
    N = index.ntotal
    sel = len(cand_set) / N if N > 0 else max(selectivity, 1e-6)
    ef = _compute_ef(sel, k)
    params = faiss.SearchParametersHNSW()
    params.efSearch = ef
    qv = np.ascontiguousarray(query_vec.reshape(1, -1).astype(np.float32))
    t0 = time.perf_counter()
    D, I = index.search(qv, min(ef, N), params=params)
    t1 = time.perf_counter()
    retrieved = [int(i) for i in I[0] if i >= 0 and int(i) in cand_set][:k]
    return retrieved, (t1 - t0) * 1000.0


def recall_at_k(retrieved, true_neighbors, k):
    if not true_neighbors:
        return 0.0
    true_set = set(true_neighbors[:k])
    hit = sum(1 for r in retrieved[:k] if r in true_set)
    return hit / min(k, len(true_set))


# ── Query sampling ────────────────────────────────────────────────────────────

def sample_queries_for_selectivity(
    target_sel: float,
    gt_queries: list[dict],
    embeddings: np.ndarray,
    N: int,
    n_queries: int,
    tolerance: float = 0.5,   # ±50% of target selectivity
) -> list[dict]:
    """
    Find GT queries whose selectivity is within tolerance of target_sel.
    If not enough GT queries exist at that selectivity, synthesise new queries
    by randomly sampling candidate sets of the right size.
    """
    lo = target_sel * (1 - tolerance)
    hi = target_sel * (1 + tolerance)

    matching = [q for q in gt_queries if lo <= q["selectivity"] <= hi]

    if len(matching) >= n_queries:
        idxs = np.random.choice(len(matching), n_queries, replace=False)
        return [matching[i] for i in idxs]

    # Not enough GT queries at this selectivity — return what we have
    # (caller handles small-N gracefully)
    return matching


def synthesise_queries_at_selectivity(
    target_sel: float,
    embeddings: np.ndarray,
    N: int,
    n_queries: int,
    existing_query_idxs: set,
) -> list[dict]:
    """
    Synthesise queries at a target selectivity by picking a random subset
    of items as the candidate pool.
    Uses a random contiguous-ish selection so it reflects realistic item clusters.
    """
    n_cands = max(K + 2, int(round(target_sel * N)))
    results = []

    for _ in range(n_queries):
        # Pick a random anchor item and take its nearest neighbours as the pool
        anchor = np.random.randint(N)
        # Simple random pool (we don't have a second index to do true kNN pool)
        pool_idxs = np.random.choice(N, n_cands, replace=False).astype(np.int64)
        pool_idxs = np.unique(pool_idxs)
        if len(pool_idxs) < K + 1:
            continue

        query_idx = int(pool_idxs[0])
        cand_excl = pool_idxs[pool_idxs != query_idx]
        query_vec = embeddings[query_idx]
        cand_vecs = embeddings[cand_excl]
        sims      = cand_vecs @ query_vec
        top_k     = np.argpartition(-sims, min(K, len(cand_excl)-1))[:K]
        top_k     = top_k[np.argsort(-sims[top_k])]
        true_neighbors = cand_excl[top_k].tolist()

        results.append({
            "query_idx":     query_idx,
            "selectivity":   len(cand_excl) / N,
            "candidate_idxs": cand_excl.tolist(),   # query_idx already excluded
            "true_neighbors": true_neighbors,
        })
        if len(results) >= n_queries:
            break

    return results


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    print("=" * 70)
    print("SELECTIVITY SPECTRUM — Pre vs Post crossover analysis")
    print("=" * 70)

    # ── Load ──────────────────────────────────────────────────────────────────
    print("\nLoading embeddings ...")
    embeddings = np.load(EMBEDDINGS_NPY).astype(np.float32)
    N = len(embeddings)
    print(f"  {N:,} × {embeddings.shape[1]}")

    print("Loading metadata ...")
    meta = pd.read_csv(METADATA_CSV)

    print("Loading ground truth ...")
    with open(GROUND_TRUTH) as f:
        gt_queries = json.load(f)
    existing_query_idxs = set(q["query_idx"] for q in gt_queries)
    print(f"  {len(gt_queries)} queries  |  {len(set(q['selectivity'] for q in gt_queries))} distinct selectivities")

    print("Loading FAISS HNSW index ...")
    index = faiss.read_index(str(HNSW_INDEX))
    print(f"  Index loaded. ntotal={index.ntotal:,}")

    # ── Build GT selectivity bins ──────────────────────────────────────────────
    # Group GT queries by their actual selectivity value.
    # For each SELECTIVITY_SWEEP target, find the closest GT bin (by log-distance)
    # and sample from it.  Fall back to synthetic only if no GT bin is close enough.
    gt_by_sel: dict[float, list[dict]] = defaultdict(list)
    for q in gt_queries:
        gt_by_sel[round(q["selectivity"], 6)].append(q)

    gt_sel_values = sorted(gt_by_sel.keys())

    def closest_gt_bin(target: float) -> tuple[float, list[dict]]:
        """Return (closest_sel, queries) from GT, using log-distance."""
        best_sel  = min(gt_sel_values, key=lambda s: abs(np.log(s + 1e-9) - np.log(target + 1e-9)))
        return best_sel, gt_by_sel[best_sel]

    # ── Sweep ─────────────────────────────────────────────────────────────────
    print(f"\nSweeping {len(SELECTIVITY_SWEEP)} selectivity points ...")
    print(f"  {[f'{s*100:.1f}%' for s in SELECTIVITY_SWEEP]}")

    records = []   # one per (selectivity_point, strategy)

    for target_sel in SELECTIVITY_SWEEP:
        # Find closest GT bin
        closest_sel, bin_queries = closest_gt_bin(target_sel)
        log_ratio = abs(np.log(closest_sel + 1e-9) - np.log(target_sel + 1e-9))

        if log_ratio < 1.0 and len(bin_queries) >= 3:
            # Use GT bin — within one order of magnitude, good enough
            n_draw  = min(N_QUERIES_PER_POINT, len(bin_queries))
            indices = np.random.choice(len(bin_queries), n_draw, replace=False)
            queries = [bin_queries[i] for i in indices]
            source  = f"GT@{closest_sel*100:.3f}%"
        else:
            # Fall back to synthesised random pools
            queries = synthesise_queries_at_selectivity(
                target_sel, embeddings, N, N_QUERIES_PER_POINT, existing_query_idxs
            )
            source = "synthetic"

        if not queries:
            print(f"  {target_sel*100:.1f}%: no queries — skipping")
            continue

        pre_latencies, post_latencies = [], []
        pre_recalls,   post_recalls   = [], []

        for q in queries:
            # Always exclude query_idx from candidate set — GT may include it
            query_idx_q = int(q["query_idx"])
            cand_idxs   = np.array(
                [i for i in q["candidate_idxs"] if i != query_idx_q],
                dtype=np.int64,
            )
            true_nbrs   = q["true_neighbors"]
            query_vec   = embeddings[query_idx_q].astype(np.float32)
            cand_set    = set(cand_idxs.tolist())

            q_sel = q.get("selectivity", len(cand_idxs) / N)

            # Bitmap pre-filter (FAISS IDSelectorBitmap, filter-in-graph)
            ret_pre, lat_pre = run_bitmap_pre_filter(index, query_vec, cand_idxs, K, q_sel)
            pre_latencies.append(lat_pre)
            pre_recalls.append(recall_at_k(ret_pre, true_nbrs, K))

            # Post-filter (HNSW unrestricted, filter-after-graph)
            ret_post, lat_post = run_post_filter(index, query_vec, cand_set, K, q_sel)
            post_latencies.append(lat_post)
            post_recalls.append(recall_at_k(ret_post, true_nbrs, K))

        actual_sel   = np.mean([q["selectivity"] for q in queries])
        n_cands_mean = np.mean([len(q["candidate_idxs"]) for q in queries])

        pre_lat_p50  = float(np.percentile(pre_latencies,  50))
        pre_lat_p95  = float(np.percentile(pre_latencies,  95))
        post_lat_p50 = float(np.percentile(post_latencies, 50))
        post_lat_p95 = float(np.percentile(post_latencies, 95))
        pre_rec      = float(np.mean(pre_recalls))
        post_rec     = float(np.mean(post_recalls))

        records.append({
            "target_selectivity":  round(target_sel, 4),
            "actual_selectivity":  round(float(actual_sel), 4),
            "n_queries":           len(queries),
            "n_cands_mean":        round(float(n_cands_mean)),
            "pre_lat_p50_ms":      round(pre_lat_p50,  3),
            "pre_lat_p95_ms":      round(pre_lat_p95,  3),
            "post_lat_p50_ms":     round(post_lat_p50, 3),
            "post_lat_p95_ms":     round(post_lat_p95, 3),
            "pre_recall":          round(pre_rec,  4),
            "post_recall":         round(post_rec, 4),
            "latency_crossover":   pre_lat_p50 > post_lat_p50,
        })

        crossover_marker = " ◀ CROSSOVER" if pre_lat_p50 > post_lat_p50 else ""
        print(f"  sel={target_sel*100:5.1f}%  n={len(queries):3d}  [{source:<18}]  "
              f"pre={pre_lat_p50:7.2f}ms  post={post_lat_p50:6.2f}ms  "
              f"pre_rec={pre_rec:.3f}  post_rec={post_rec:.3f}"
              f"{crossover_marker}")

    # ── Find crossover point ───────────────────────────────────────────────────
    crossover_sel = None
    for i in range(len(records) - 1):
        a, b = records[i], records[i + 1]
        if a["pre_lat_p50_ms"] <= a["post_lat_p50_ms"] and \
           b["pre_lat_p50_ms"] >  b["post_lat_p50_ms"]:
            # Linear interpolation
            x1, y1_pre, y1_post = a["actual_selectivity"], a["pre_lat_p50_ms"], a["post_lat_p50_ms"]
            x2, y2_pre, y2_post = b["actual_selectivity"], b["pre_lat_p50_ms"], b["post_lat_p50_ms"]
            # Solve: pre(x) = post(x)
            d1 = y1_pre - y1_post
            d2 = y2_pre - y2_post
            if d2 != d1:
                crossover_sel = x1 + (x2 - x1) * (-d1 / (d2 - d1))
            else:
                crossover_sel = (x1 + x2) / 2
            break

    if crossover_sel is None:
        # Check if pre is always faster or always slower
        if all(r["pre_lat_p50_ms"] <= r["post_lat_p50_ms"] for r in records):
            crossover_sel = records[-1]["actual_selectivity"]
            print(f"\n  ℹ️  Pre-filter is faster at all measured selectivities.")
        elif all(r["pre_lat_p50_ms"] > r["post_lat_p50_ms"] for r in records):
            crossover_sel = records[0]["actual_selectivity"]
            print(f"\n  ℹ️  Post-filter is faster at all measured selectivities.")

    print(f"\n  Estimated crossover selectivity: {crossover_sel*100:.2f}%"
          if crossover_sel else "\n  Could not estimate crossover.")

    # ── Save JSON ──────────────────────────────────────────────────────────────
    output = {
        "crossover_selectivity": round(crossover_sel, 4) if crossover_sel else None,
        "n_queries_per_point":   N_QUERIES_PER_POINT,
        "ef_quality":            EF_QUALITY,
        "ef_max":                EF_MAX,
        "records":               records,
    }
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    with open(OUTPUT_JSON, "w") as f:
        json.dump(output, f, indent=2)
    print(f"\nSaved JSON → {OUTPUT_JSON}")

    # ── Plot ──────────────────────────────────────────────────────────────────
    print("Generating plot ...")

    sels       = [r["actual_selectivity"] * 100 for r in records]
    pre_lats   = [r["pre_lat_p50_ms"]  for r in records]
    post_lats  = [r["post_lat_p50_ms"] for r in records]
    pre_recs   = [r["pre_recall"]  * 100 for r in records]
    post_recs  = [r["post_recall"] * 100 for r in records]

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 8), sharex=True)

    # ── Top panel: latency ────────────────────────────────────────────────────
    ax1.plot(sels, pre_lats,  "o-", color="#2196F3", lw=2, ms=6, label="Bitmap Pre-filter (p50)")
    ax1.plot(sels, post_lats, "s-", color="#F44336", lw=2, ms=6, label="Post-filter (p50)")

    # Shade zone boundaries
    ax1.axvspan(0, SELECTIVITY_RARE_MAX * 100,
                alpha=0.07, color="#FF9800", label="Rare zone (<3%)")
    ax1.axvspan(SELECTIVITY_RARE_MAX * 100, SELECTIVITY_MEDIUM_MAX * 100,
                alpha=0.07, color="#4CAF50", label="Medium zone (3–17%)")
    ax1.axvspan(SELECTIVITY_MEDIUM_MAX * 100, max(sels) * 1.05,
                alpha=0.07, color="#9C27B0", label="Common zone (>17%)")

    # Mark crossover
    if crossover_sel:
        ax1.axvline(crossover_sel * 100, color="black", lw=1.5, ls="--", alpha=0.7)
        ax1.text(crossover_sel * 100 + 0.3, ax1.get_ylim()[1] * 0.05,
                 f"Crossover\n{crossover_sel*100:.1f}%",
                 fontsize=9, va="bottom", color="black")

    ax1.set_ylabel("Latency p50 (ms)", fontsize=11)
    ax1.set_title("Bitmap Pre-filter vs Post-filter: Latency & Recall vs Selectivity",
                  fontsize=13, fontweight="bold")
    ax1.legend(loc="upper left", fontsize=9, ncol=2)
    ax1.set_yscale("log")
    ax1.yaxis.set_major_formatter(mticker.ScalarFormatter())
    ax1.grid(True, which="both", alpha=0.3)

    # ── Bottom panel: recall ──────────────────────────────────────────────────
    ax2.plot(sels, pre_recs,  "o-", color="#2196F3", lw=2, ms=6, label="Bitmap Pre-filter recall@10")
    ax2.plot(sels, post_recs, "s-", color="#F44336", lw=2, ms=6, label="Post-filter recall@10")

    ax2.axvspan(0, SELECTIVITY_RARE_MAX * 100,   alpha=0.07, color="#FF9800")
    ax2.axvspan(SELECTIVITY_RARE_MAX * 100, SELECTIVITY_MEDIUM_MAX * 100,
                alpha=0.07, color="#4CAF50")
    ax2.axvspan(SELECTIVITY_MEDIUM_MAX * 100, max(sels) * 1.05,
                alpha=0.07, color="#9C27B0")

    if crossover_sel:
        ax2.axvline(crossover_sel * 100, color="black", lw=1.5, ls="--", alpha=0.7)

    ax2.axhline(95, color="gray", lw=1, ls=":", alpha=0.8, label="95% SLA target")
    ax2.set_xlabel("Filter Selectivity (%)", fontsize=11)
    ax2.set_ylabel("Recall@10 (%)", fontsize=11)
    ax2.set_ylim(0, 105)
    ax2.legend(loc="lower right", fontsize=9)
    ax2.grid(True, alpha=0.3)

    # x-axis: log scale with % labels
    ax2.set_xscale("log")
    ax1.set_xscale("log")
    tick_vals = [0.1, 0.5, 1, 2, 3, 5, 8, 10, 15, 20, 30]
    for ax in (ax1, ax2):
        ax.set_xticks(tick_vals)
        ax.xaxis.set_major_formatter(mticker.FuncFormatter(lambda v, _: f"{v:.0f}%" if v >= 1 else f"{v:.1f}%"))

    plt.tight_layout()
    plt.savefig(OUTPUT_PNG, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Saved plot  → {OUTPUT_PNG}")

    # ── Console summary ───────────────────────────────────────────────────────
    print("\n" + "=" * 70)
    print("SELECTIVITY SPECTRUM SUMMARY")
    print("=" * 70)
    print(f"\n  Crossover selectivity (pre=post latency): "
          f"{crossover_sel*100:.2f}%\n" if crossover_sel else "  Crossover not found\n")

    print(f"  {'Sel%':>8}  {'n_cands':>8}  {'pre_ms':>8}  {'post_ms':>8}  "
          f"{'pre_rec':>8}  {'post_rec':>8}  {'winner':>8}")
    print("  " + "-" * 70)
    for r in records:
        winner = "pre" if r["pre_lat_p50_ms"] <= r["post_lat_p50_ms"] else "post"
        print(f"  {r['actual_selectivity']*100:>7.2f}%  "
              f"{r['n_cands_mean']:>8.0f}  "
              f"{r['pre_lat_p50_ms']:>8.2f}  "
              f"{r['post_lat_p50_ms']:>8.2f}  "
              f"{r['pre_recall']:>8.3f}  "
              f"{r['post_recall']:>8.3f}  "
              f"{winner:>8}")

    print("\nDone.")


if __name__ == "__main__":
    main()
