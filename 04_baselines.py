"""
04_baselines.py — Build FAISS HNSW index and benchmark both static baseline strategies.

Run:
    python 04_baselines.py

Prerequisites:
    Run 01_prepare_data.py, 02_embed.py, 03_ground_truth.py first.

Output files:
    data/hnsw_index.faiss         — FAISS IndexHNSWFlat index (reused by Bandit-CBO)
    results/baselines_results.json

Strategies benchmarked:
    1. post_filter       — HNSW search first (no filter), keep only results in
                           candidate_set.  efSearch is inflated to recover enough
                           valid results after filtering.

    2. bitmap_pre_filter — HNSW search with a FAISS IDSelectorBitmap C-level mask.
                           Graph traversal is restricted to candidate nodes at the
                           C++ level — no Python GIL crossings per node.  efSearch
                           is inflated by the same formula to ensure K results are
                           found within the constrained subgraph.

Both strategies use the same FAISS IndexHNSWFlat index, making the comparison
between "filter-after-graph" (post) and "filter-in-graph" (bitmap-pre) symmetric:
both are approximate, both are HNSW-based.

Metrics collected per query:
    - latency_ms  (wall-clock milliseconds)
    - recall@K    (fraction of true_neighbors found)
    - n_results   (actual number of results returned)
"""

import json
import time
import numpy as np
import pandas as pd
import faiss
from pathlib import Path
from tqdm import tqdm
from collections import defaultdict

from config import (
    EMBEDDINGS_NPY, METADATA_CSV, GROUND_TRUTH, HNSW_INDEX,
    BASELINE_RESULTS, DATA_DIR, RESULTS_DIR,
    K, EMBEDDING_DIM,
    HNSW_M, HNSW_EF_CONSTR,
    EF_QUALITY, EF_MAX,
)

RESULTS_DIR.mkdir(parents=True, exist_ok=True)


# ── Index build / load ─────────────────────────────────────────────────────────

def validate_embeddings(embeddings: np.ndarray) -> None:
    """
    Assert that embeddings are L2-normalised (unit-norm).

    Required because we use METRIC_INNER_PRODUCT in FAISS HNSW.
    For unit-norm vectors, inner product = cosine similarity, so the
    index correctly retrieves cosine nearest neighbours.  If vectors are
    not unit-norm, inner product ≠ cosine similarity and recall is wrong.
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


def build_hnsw_index(embeddings: np.ndarray, path: Path):
    """
    Build (or load) a FAISS IndexHNSWFlat over the full corpus.

    Uses METRIC_INNER_PRODUCT.  For L2-normalised embeddings, inner product
    equals cosine similarity, so the index finds true cosine nearest neighbours.

    Saves to path as a FAISS binary file (.faiss).
    """
    if path.exists():
        print(f"  Loading existing FAISS index from {path} ...")
        index = faiss.read_index(str(path))
        print(f"  Index ready. ntotal={index.ntotal:,}")
        return index

    print(f"  Building FAISS HNSW index "
          f"(M={HNSW_M}, efConstruction={HNSW_EF_CONSTR}) ...")
    d = embeddings.shape[1]
    index = faiss.IndexHNSWFlat(d, HNSW_M, faiss.METRIC_INNER_PRODUCT)
    index.hnsw.efConstruction = HNSW_EF_CONSTR

    emb_f32 = np.ascontiguousarray(embeddings.astype(np.float32))
    index.add(emb_f32)

    print(f"  Saving index to {path} ...")
    faiss.write_index(index, str(path))
    print(f"  Index saved. ntotal={index.ntotal:,}")
    return index


# ── Recall helper ──────────────────────────────────────────────────────────────

def recall_at_k(retrieved: list[int], ground_truth: list[int], k: int) -> float:
    """Recall@K = |retrieved ∩ ground_truth[:K]| / K"""
    gt_set = set(ground_truth[:k])
    hits = sum(1 for r in retrieved[:k] if r in gt_set)
    return hits / k if k > 0 else 0.0


# ── ef inflation helper ───────────────────────────────────────────────────────

def _compute_ef(selectivity: float, k: int) -> int:
    """
    Compute inflated efSearch for both post_filter and bitmap_pre_filter.

    Formula:
      ef_for_filter = ceil(3.0 * k / selectivity)
        → 3× safety margin ensures K valid results survive post-filter,
          or that the constrained subgraph returns K results for bitmap-pre.
      ef = clamp(max(EF_QUALITY, ef_for_filter), lo=EF_QUALITY, hi=EF_MAX)
        → EF_QUALITY=512 prevents premature graph traversal termination.
        → EF_MAX=8192 bounds worst-case latency.

    Zone examples (k=10):
      rare   (0.3%):  ef = min(max(512, 10000), 8192) = 8192
      rare   (1%):    ef = min(max(512,  3000), 8192) = 3000
      medium (8.4%):  ef = min(max(512,   357), 8192) =  512
      common (31%):   ef = min(max(512,    97), 8192) =  512
    """
    sel = max(selectivity, 1e-6)
    ef_for_filter = int(3.0 * k / sel)
    return min(max(EF_QUALITY, ef_for_filter), EF_MAX)


# ── Bitmap helper ─────────────────────────────────────────────────────────────

def build_bitmap(candidate_idxs: np.ndarray, N: int) -> np.ndarray:
    """
    Build a byte-packed bitmap where bit i = 1 iff i ∈ candidate_idxs.

    Uses LSB-first packing (bitorder='little') to match FAISS IDSelectorBitmap's
    internal convention:
        (bitmap[id >> 3] >> (id & 7)) & 1

    Returns a C-contiguous uint8 array of (N + 7) // 8 bytes.
    """
    bool_mask = np.zeros(N, dtype=np.uint8)
    bool_mask[candidate_idxs] = 1
    return np.packbits(bool_mask, bitorder='little')


# ── Strategy implementations ───────────────────────────────────────────────────

def post_filter(
    index,
    query_vec: np.ndarray,
    candidate_set: set[int],
    k: int,
    selectivity: float,
) -> tuple[list[int], float]:
    """
    Post-filter: HNSW search unrestricted, then keep only results in candidate_set.

    efSearch is inflated via _compute_ef to recover enough valid results after the
    filter.  SearchParametersHNSW is used for thread-safe per-query ef setting.

    Returns (results, latency_ms).
    """
    N = index.ntotal
    sel = len(candidate_set) / N if N > 0 else max(selectivity, 1e-6)
    ef = _compute_ef(sel, k)
    search_k = min(ef, N)

    params = faiss.SearchParametersHNSW()
    params.efSearch = ef

    qv = np.ascontiguousarray(query_vec.reshape(1, -1).astype(np.float32))
    t0 = time.perf_counter()
    D, I = index.search(qv, search_k, params=params)
    t1 = time.perf_counter()

    retrieved = [int(i) for i in I[0] if i >= 0 and int(i) in candidate_set][:k]
    return retrieved, (t1 - t0) * 1000.0


def bitmap_pre_filter(
    index,
    query_vec: np.ndarray,
    candidate_idxs: np.ndarray,
    k: int,
    selectivity: float,
) -> tuple[list[int], float]:
    """
    Bitmap pre-filter: constrain HNSW graph traversal via FAISS IDSelectorBitmap.

    The bitmap is a C-level mask (uint8 array, LSB-first) passed directly to the
    FAISS HNSW search kernel.  No Python callbacks, no GIL acquisition per node.
    The graph only follows edges whose destination node has its bit set.

    efSearch is inflated via _compute_ef so the constrained traversal still finds
    K valid neighbours even at low selectivity.

    Returns (results, latency_ms).
    """
    N = index.ntotal
    bm = build_bitmap(candidate_idxs, N)

    sel_obj = faiss.IDSelectorBitmap(N, faiss.swig_ptr(bm))
    ef = _compute_ef(selectivity, k)

    params = faiss.SearchParametersHNSW()
    params.efSearch = ef
    params.sel = sel_obj

    qv = np.ascontiguousarray(query_vec.reshape(1, -1).astype(np.float32))
    t0 = time.perf_counter()
    D, I = index.search(qv, k, params=params)
    t1 = time.perf_counter()

    # bm must stay alive until after index.search — Python GC cannot collect it
    # mid-search.  The assignment above keeps it referenced; no explicit del needed.
    retrieved = [int(i) for i in I[0] if i >= 0]
    return retrieved, (t1 - t0) * 1000.0


# ── Benchmark runner ───────────────────────────────────────────────────────────

def run_baseline(
    strategy: str,
    ground_truth_queries: list[dict],
    embeddings: np.ndarray,
    index,
    k: int,
) -> list[dict]:
    """
    Run a single baseline strategy over all ground-truth queries.
    Returns list of per-query result dicts.
    """
    results = []

    for qt in tqdm(ground_truth_queries, desc=f"  {strategy:22s}"):
        query_vec = embeddings[qt["query_idx"]].copy()
        # Exclude query item from its own candidate set.
        # Without this exclusion, the query item itself appears in the candidate
        # pool with similarity = 1.0, displacing one true neighbour and
        # permanently capping recall at (K-1)/K = 0.9.
        cand_idxs     = np.array(
            [i for i in qt["candidate_idxs"] if i != qt["query_idx"]])
        candidate_set = set(cand_idxs.tolist())
        true_nbrs     = qt["true_neighbors"]
        selectivity   = qt["selectivity"]
        zone          = qt["zone"]

        if strategy == "post_filter":
            retrieved, latency = post_filter(
                index, query_vec, candidate_set, k, selectivity)
        elif strategy == "bitmap_pre_filter":
            retrieved, latency = bitmap_pre_filter(
                index, query_vec, cand_idxs, k, selectivity)
        else:
            raise ValueError(f"Unknown strategy: {strategy}")

        rec_at_k = recall_at_k(retrieved, true_nbrs, k)

        results.append({
            "query_id":     qt["query_id"],
            "strategy":     strategy,
            "filter_col":   qt["filter_col"],
            "filter_value": qt["filter_value"],
            "selectivity":  selectivity,
            "zone":         zone,
            "latency_ms":   round(latency, 4),
            "recall":       round(rec_at_k, 4),
            "n_results":    len(retrieved),
        })

    return results


def print_summary(all_results: list[dict]) -> None:
    """Print per-strategy, per-zone aggregated metrics."""
    by_strat: dict[str, list] = defaultdict(list)
    for r in all_results:
        by_strat[r["strategy"]].append(r)

    print(f"\n{'='*72}")
    print(f"{'Strategy':24s}  {'Zone':6s}  {'N':4s}  {'Recall':7s}  "
          f"{'p50 ms':8s}  {'p95 ms':8s}  {'p99 ms':8s}")
    print(f"{'-'*72}")

    for strategy, rows in sorted(by_strat.items()):
        for zone in ["rare", "medium", "common", "ALL"]:
            subset = [r for r in rows if zone == "ALL" or r["zone"] == zone]
            if not subset:
                continue
            recalls   = [r["recall"] for r in subset]
            latencies = sorted([r["latency_ms"] for r in subset])
            n = len(latencies)
            p50 = latencies[int(n * 0.50)]
            p95 = latencies[int(n * 0.95)]
            p99 = latencies[min(int(n * 0.99), n - 1)]
            print(f"{strategy:24s}  {zone:6s}  {n:4d}  "
                  f"{sum(recalls)/n:.4f}   {p50:8.2f}   {p95:8.2f}   {p99:8.2f}")
        print()

    print(f"{'='*72}\n")


def main():
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    print("Loading embeddings ...")
    embeddings = np.load(EMBEDDINGS_NPY).astype(np.float32)
    N = len(embeddings)
    print(f"  {N:,} vectors  dim={embeddings.shape[1]}")
    validate_embeddings(embeddings)

    print("Loading ground truth ...")
    with open(GROUND_TRUTH) as f:
        gt_queries = json.load(f)
    print(f"  {len(gt_queries)} queries")

    print("\nBuilding / loading FAISS HNSW index ...")
    index = build_hnsw_index(embeddings, HNSW_INDEX)

    all_results = []
    for strategy in ["post_filter", "bitmap_pre_filter"]:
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
