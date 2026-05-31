"""
04_baselines.py — Build HNSW index and benchmark all three static baseline strategies.

Run:
    python 04_baselines.py

Prerequisites:
    Run 01_prepare_data.py, 02_embed.py, 03_ground_truth.py first.

Output files:
    data/hnsw_index.bin          — the built HNSW index (reused by Bandit-CBO)
    results/baselines_results.json

Strategies benchmarked:
    1. post_filter  — ANN search first, filter results afterward
                      (may return < K results if too many are filtered out)
    2. pre_filter   — filter candidates first, then exact kNN on the subset
                      (correct recall but O(|subset|) complexity)
    3. bitmap       — HNSW search with a valid-node mask passed to hnswlib
                      (single-stage filtering, in-graph pruning)

Metrics collected per query:
    - latency_ms  (wall-clock milliseconds)
    - recall@K    (fraction of true_neighbors found)
    - n_results   (actual number of results returned)
"""

import json
import time
import numpy as np
import pandas as pd
import hnswlib
from pathlib import Path
from tqdm import tqdm
from collections import defaultdict

from config import (
    EMBEDDINGS_NPY, METADATA_CSV, GROUND_TRUTH, HNSW_INDEX,
    BASELINE_RESULTS, DATA_DIR, RESULTS_DIR,
    K, EMBEDDING_DIM,
    HNSW_M, HNSW_EF_CONSTR, HNSW_EF_SEARCH, HNSW_SPACE,
)

RESULTS_DIR.mkdir(parents=True, exist_ok=True)


# ── Index build ────────────────────────────────────────────────────────────

def validate_embeddings(embeddings: np.ndarray) -> None:
    """
    Assert that embeddings are L2-normalised (unit-norm).
    Required because we use inner-product space ("ip") in hnswlib and
    dot-product for cosine similarity in pre_filter / exact_knn.
    If vectors are not unit-norm, inner product ≠ cosine similarity and
    all recall numbers are wrong.
    """
    norms = np.linalg.norm(embeddings, axis=1)
    max_dev = float(np.max(np.abs(norms - 1.0)))
    if max_dev > 0.01:
        raise ValueError(
            f"Embeddings are NOT unit-norm (max |norm-1| = {max_dev:.4f}). "
            f"Run: embeddings = embeddings / np.linalg.norm(embeddings, axis=1, keepdims=True) "
            f"and re-save the .npy file before continuing."
        )
    print(f"  ✅ Embeddings unit-norm check passed (max deviation {max_dev:.2e})")


def build_hnsw_index(embeddings: np.ndarray, path: Path) -> hnswlib.Index:
    """Build (or load) an HNSW index over the full corpus."""
    space = "ip" if HNSW_SPACE == "cosine" else "l2"
    # For cosine: embeddings are L2-normalised, so inner product == cosine similarity

    index = hnswlib.Index(space=space, dim=EMBEDDING_DIM)

    if path.exists():
        print(f"  Loading existing HNSW index from {path} ...")
        index.load_index(str(path), max_elements=len(embeddings))
        index.set_ef(HNSW_EF_SEARCH)
        return index

    print(f"  Building HNSW index (M={HNSW_M}, ef_construction={HNSW_EF_CONSTR}) ...")
    N = len(embeddings)
    index.init_index(max_elements=N, ef_construction=HNSW_EF_CONSTR, M=HNSW_M)
    index.add_items(embeddings, list(range(N)))
    index.set_ef(HNSW_EF_SEARCH)
    print(f"  Saving index to {path} ...")
    index.save_index(str(path))
    return index


# ── Recall helper ──────────────────────────────────────────────────────────

def recall_at_k(retrieved: list[int], ground_truth: list[int], k: int) -> float:
    """Recall@K = |retrieved ∩ ground_truth[:K]| / K"""
    gt_set = set(ground_truth[:k])
    hits = sum(1 for r in retrieved[:k] if r in gt_set)
    return hits / k if k > 0 else 0.0


# ── Strategy implementations ───────────────────────────────────────────────

def post_filter(
    index: hnswlib.Index,
    query_vec: np.ndarray,
    candidate_set: set[int],
    k: int,
    ef: int,
) -> tuple[list[int], float]:
    """
    Post-filter: run ANN search unrestricted, then keep only results in candidate_set.
    efSearch is inflated (ef = max(ef, k * 10)) to increase the chance of finding
    enough valid results after filtering, but this does NOT guarantee K results.

    Returns (results, latency_ms).
    """
    # ef inflation — two-part formula:
    #
    # Part 1 — Filter coverage: ensure enough candidates survive the filter.
    #   Expected valid results from ef candidates = ef × selectivity.
    #   To guarantee K valid results with a 3× safety margin:
    #     ef_for_filter = ceil(K / selectivity × 3)
    #   This is the critical fix for RARE filters (selectivity < 3%) where
    #   the old formula was underpowered.
    #
    # Part 2 — HNSW graph quality floor:
    #   At low ef values the HNSW graph traversal terminates too early and
    #   misses true neighbours regardless of filter coverage.  We keep a
    #   minimum of EF_QUALITY=512 to preserve graph accuracy for all zones.
    #   Previous formula used len(candidate_set)//10 which accidentally gave
    #   ef=2048 for medium/common zones.  EF_QUALITY=512 is the deliberate
    #   replacement that keeps accuracy without the accidental inflation.
    #
    # Result:
    #   rare (1%):    ef = max(512, 3000) = 3000 → capped at 2048
    #   medium (8.4%):ef = max(512,  357) =  512
    #   common (31%): ef = max(512,   97) =  512
    EF_QUALITY = 512
    N_corpus   = index.get_current_count()
    sel        = len(candidate_set) / N_corpus if N_corpus > 0 else 1.0
    sel        = max(sel, 1e-6)
    safety     = 3.0
    ef_for_filter = int(safety * k / sel)
    effective_ef  = max(EF_QUALITY, ef_for_filter)
    effective_ef  = min(effective_ef, 2048)   # hard ceiling (hnswlib limit)

    index.set_ef(effective_ef)
    t0 = time.perf_counter()
    labels, _ = index.knn_query(query_vec, k=min(effective_ef, index.get_current_count()))
    t1 = time.perf_counter()

    filtered = [int(l) for l in labels[0] if int(l) in candidate_set][:k]
    return filtered, (t1 - t0) * 1000.0


def pre_filter(
    embeddings: np.ndarray,
    query_vec: np.ndarray,
    candidate_idxs: np.ndarray,
    k: int,
) -> tuple[list[int], float]:
    """
    Pre-filter: exact brute-force kNN restricted to the candidate subset.
    O(|candidate_idxs|) — correct recall but slow for large subsets.

    Returns (results, latency_ms).
    """
    t0 = time.perf_counter()
    if len(candidate_idxs) == 0:
        return [], (time.perf_counter() - t0) * 1000.0

    cand_vecs = embeddings[candidate_idxs]          # (M, D)
    sims = cand_vecs @ query_vec                     # (M,)

    actual_k = min(k, len(candidate_idxs))
    top_local = np.argpartition(-sims, actual_k - 1)[:actual_k]
    top_local = top_local[np.argsort(-sims[top_local])]
    results = candidate_idxs[top_local].tolist()
    t1 = time.perf_counter()
    return results, (t1 - t0) * 1000.0


def bitmap_filter(
    index: hnswlib.Index,
    query_vec: np.ndarray,
    candidate_set: set[int],
    k: int,
    ef: int,
) -> tuple[list[int], float]:
    """
    Single-stage bitmap filter: pass a valid-node filter function to hnswlib.
    The HNSW graph traversal skips invalid nodes at the pointer-chasing level.

    ⚠️  IMPLEMENTATION LIMITATION — Python callback overhead:
    hnswlib's filter= parameter accepts a Python callable that is invoked
    for every HNSW node visited during graph traversal.  Each call crosses
    the pybind11 C++↔Python boundary, requiring GIL acquisition and a Python
    set lookup.  For rare filters with low selectivity, HNSW may visit tens of
    thousands of nodes before finding K valid neighbours, making the Python
    callback overhead dominate the measured latency (p99 ≈ 500 ms).

    A production bitmap filter would use a pre-allocated boolean numpy array
    passed as a C-level mask, avoiding per-node Python calls entirely.
    The latency numbers reported for this baseline therefore over-estimate the
    cost of a real bitmap implementation.  This is documented as a thesis
    limitation and does NOT affect the Bandit-CBO routing decisions (bitmap is
    a comparison baseline only, not a bandit arm).

    Returns (results, latency_ms).
    """
    index.set_ef(ef)
    t0 = time.perf_counter()
    labels, _ = index.knn_query(
        query_vec,
        k=k,
        filter=lambda idx: idx in candidate_set,
    )
    t1 = time.perf_counter()
    results = [int(l) for l in labels[0]]
    return results, (t1 - t0) * 1000.0


# ── Benchmark runner ───────────────────────────────────────────────────────

def run_baseline(
    strategy: str,
    ground_truth_queries: list[dict],
    embeddings: np.ndarray,
    index: hnswlib.Index,
    k: int,
) -> list[dict]:
    """
    Run a single baseline strategy over all ground-truth queries.
    Returns list of per-query result dicts.
    """
    results = []

    for qt in tqdm(ground_truth_queries, desc=f"  {strategy:12s}"):
        query_vec    = embeddings[qt["query_idx"]].copy()
        # Exclude the query item from its own candidate set.
        # candidate_idxs in the GT file includes query_idx (it is the full filter-matching
        # corpus). Without this exclusion, pre_filter finds the query item itself with
        # similarity=1.0 as the #1 result, displacing one true neighbour and capping
        # recall at (K-1)/K = 0.9 for every pre_filter query.
        cand_idxs    = np.array([i for i in qt["candidate_idxs"] if i != qt["query_idx"]])
        candidate_set= set(cand_idxs.tolist())
        true_nbrs    = qt["true_neighbors"]
        selectivity  = qt["selectivity"]
        zone         = qt["zone"]

        if strategy == "post_filter":
            retrieved, latency = post_filter(
                index, query_vec, candidate_set, k, HNSW_EF_SEARCH)
        elif strategy == "pre_filter":
            retrieved, latency = pre_filter(
                embeddings, query_vec, cand_idxs, k)
        elif strategy == "bitmap":
            retrieved, latency = bitmap_filter(
                index, query_vec, candidate_set, k, HNSW_EF_SEARCH)
        else:
            raise ValueError(f"Unknown strategy: {strategy}")

        rec_at_k = recall_at_k(retrieved, true_nbrs, k)

        results.append({
            "query_id":    qt["query_id"],
            "strategy":    strategy,
            "filter_col":  qt["filter_col"],
            "filter_value":qt["filter_value"],
            "selectivity": selectivity,
            "zone":        zone,
            "latency_ms":  round(latency, 4),
            "recall":      round(rec_at_k, 4),
            "n_results":   len(retrieved),
        })

    return results


def print_summary(all_results: list[dict]) -> None:
    """Print per-strategy, per-zone aggregated metrics."""
    by_strat: dict[str, list] = defaultdict(list)
    for r in all_results:
        by_strat[r["strategy"]].append(r)

    print(f"\n{'='*70}")
    print(f"{'Strategy':12s}  {'Zone':6s}  {'N':4s}  {'Recall':7s}  "
          f"{'p50 ms':8s}  {'p95 ms':8s}  {'p99 ms':8s}")
    print(f"{'-'*70}")

    for strategy, rows in sorted(by_strat.items()):
        for zone in ["rare", "medium", "common", "ALL"]:
            subset = [r for r in rows if zone == "ALL" or r["zone"] == zone]
            if not subset:
                continue
            recalls  = [r["recall"] for r in subset]
            latencies= sorted([r["latency_ms"] for r in subset])
            n = len(latencies)
            p50 = latencies[int(n * 0.50)]
            p95 = latencies[int(n * 0.95)]
            p99 = latencies[min(int(n * 0.99), n - 1)]
            print(f"{strategy:12s}  {zone:6s}  {n:4d}  "
                  f"{sum(recalls)/n:.4f}   {p50:8.2f}   {p95:8.2f}   {p99:8.2f}")
        print()

    print(f"{'='*70}\n")


def main():
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    print(f"Loading embeddings ...")
    embeddings = np.load(EMBEDDINGS_NPY).astype(np.float32)
    N = len(embeddings)
    print(f"  {N:,} vectors  dim={embeddings.shape[1]}")
    validate_embeddings(embeddings)

    print(f"Loading ground truth ...")
    with open(GROUND_TRUTH) as f:
        gt_queries = json.load(f)
    print(f"  {len(gt_queries)} queries")

    print(f"\nBuilding / loading HNSW index ...")
    index = build_hnsw_index(embeddings, HNSW_INDEX)
    print(f"  Index ready. Element count: {index.get_current_count():,}")

    all_results = []
    for strategy in ["post_filter", "pre_filter", "bitmap"]:
        print(f"\nRunning strategy: {strategy}")
        results = run_baseline(strategy, gt_queries, embeddings, index, K)
        all_results.extend(results)

    print_summary(all_results)

    print(f"Saving results to {BASELINE_RESULTS} ...")
    with open(BASELINE_RESULTS, "w") as f:
        json.dump(all_results, f, indent=2)
    print("Done.")


if __name__ == "__main__":
    main()
