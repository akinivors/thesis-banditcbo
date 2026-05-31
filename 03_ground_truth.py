"""
03_ground_truth.py — Build the Golden Standard ground-truth set.

Run:
    python 03_ground_truth.py

Prerequisites:
    Run 01_prepare_data.py and 02_embed.py first.

Output files:
    data/ground_truth.json   — list of query dicts, each with:
        {
          "query_id":       int,
          "query_idx":      int,       # row index into embeddings array
          "filter_col":     str,       # "brand" or "main_cat"
          "filter_value":   str,       # e.g. "Sony" or "Camera & Photo"
          "selectivity":    float,     # fraction of corpus matching the filter
          "zone":           str,       # "rare" | "medium" | "common"
          "candidate_idxs": [int],     # ALL corpus indices matching the filter
                                       # ⚠️  INCLUDES query_idx itself.
                                       # Every consumer MUST exclude query_idx:
                                       #   cands = [i for i in candidate_idxs if i != query_idx]
          "true_neighbors": [int],     # top-K indices by exact cosine similarity
                                       # Computed on candidate_idxs EXCLUDING query_idx.
                                       # Does NOT contain query_idx.
        }

Method:
    - GT_QUERIES_PER_ZONE queries per zone = 3 * GT_QUERIES_PER_ZONE total
    - Rare zone is further stratified into 3 sub-tiers to ensure coverage of
      economically realistic brand filters (e.g. Sony, Dell) not just micro-brands:
          very_rare  : selectivity <  0.05%   — 25% of rare quota
          low_rare   : selectivity  0.05–0.5% — 25% of rare quota
          moderate_rare: selectivity 0.5–3%   — 50% of rare quota  ← most important
    - For each query, run exact brute-force kNN restricted to filter-matching rows
    - Uses numpy dot-product for cosine similarity (embeddings are already L2-normalised)
"""

import json
import numpy as np
import pandas as pd
import random
from pathlib import Path
from collections import defaultdict
from tqdm import tqdm

from config import (
    EMBEDDINGS_NPY, METADATA_CSV, GROUND_TRUTH, DATA_DIR,
    K, RANDOM_SEED,
    GT_QUERIES_PER_ZONE, GT_MAX_QUERIES_PER_FILTER,
    SELECTIVITY_RARE_MAX, SELECTIVITY_MEDIUM_MAX,
    FILTER_COLUMNS,
)

random.seed(RANDOM_SEED)
np.random.seed(RANDOM_SEED)


def exact_knn(query_vec: np.ndarray, candidate_vecs: np.ndarray,
              candidate_idxs: np.ndarray, k: int) -> list[int]:
    """
    Exact top-k nearest neighbours using cosine similarity (dot product on
    L2-normalised vectors). Returns global indices of the top-k hits.
    query_vec:       shape (D,)
    candidate_vecs:  shape (M, D)
    candidate_idxs:  shape (M,)  — global index of each candidate row
    """
    if len(candidate_idxs) < k:
        # If the filtered set is smaller than k, return all of them sorted
        sims = candidate_vecs @ query_vec
        order = np.argsort(-sims)
        return candidate_idxs[order].tolist()

    sims = candidate_vecs @ query_vec          # (M,)
    top_k_local = np.argpartition(-sims, k)[:k]
    top_k_local = top_k_local[np.argsort(-sims[top_k_local])]
    return candidate_idxs[top_k_local].tolist()


def build_filter_index(metadata: pd.DataFrame, col: str) -> dict[str, np.ndarray]:
    """
    For each unique value in `col`, build an array of row indices.
    Returns {value: np.ndarray(indices)}.
    """
    idx_by_value: dict[str, list[int]] = defaultdict(list)
    for row_idx, val in zip(metadata["idx"], metadata[col]):
        if pd.notna(val) and str(val).strip():
            idx_by_value[str(val).strip()].append(int(row_idx))
    return {v: np.array(idxs) for v, idxs in idx_by_value.items()}


def zone_for(selectivity: float) -> str:
    if selectivity <= SELECTIVITY_RARE_MAX:
        return "rare"
    elif selectivity <= SELECTIVITY_MEDIUM_MAX:
        return "medium"
    else:
        return "common"


def main():
    print(f"Loading embeddings from {EMBEDDINGS_NPY} ...")
    embeddings = np.load(EMBEDDINGS_NPY).astype(np.float32)   # (N, D)
    N = embeddings.shape[0]
    print(f"  Embeddings shape: {embeddings.shape}")

    print(f"Loading metadata from {METADATA_CSV} ...")
    meta = pd.read_csv(METADATA_CSV)
    assert len(meta) == N, "Metadata / embedding count mismatch."

    # ── Build filter → candidate index maps ───────────────────────────────
    filter_maps: dict[str, dict[str, np.ndarray]] = {}
    for col in FILTER_COLUMNS:
        print(f"  Indexing filter column '{col}' ...")
        filter_maps[col] = build_filter_index(meta, col)

    # ── Compute selectivity for every (col, value) pair ───────────────────
    filter_entries: list[dict] = []   # {col, value, selectivity, zone, candidate_idxs}
    for col, idx_map in filter_maps.items():
        for val, cand_idxs in idx_map.items():
            sel = len(cand_idxs) / N
            filter_entries.append({
                "col":            col,
                "value":          val,
                "selectivity":    sel,
                "zone":           zone_for(sel),
                "candidate_idxs": cand_idxs,
            })

    # Group by zone
    by_zone: dict[str, list] = defaultdict(list)
    for entry in filter_entries:
        by_zone[entry["zone"]].append(entry)

    print(f"\nFilter pool:")
    for zone in ["rare", "medium", "common"]:
        print(f"  {zone:6s}: {len(by_zone[zone]):4d} (col, value) pairs")

    # ── Rare zone sub-tier breakdown ──────────────────────────────────────
    # The rare pool (49K+ filters) is dominated by micro-brands with <10 products.
    # Without sub-tiering, random sampling almost never hits realistic brands like
    # Sony (1.69%) or Dell (1.09%). We split into 3 tiers and allocate quota to
    # ensure the Q-table learns from economically meaningful rare queries.
    RARE_SUBTIERS = [
        ("very_rare",     0.0,    0.0005,  0.25),   # <0.05%  : micro-brands, guardrail territory
        ("low_rare",      0.0005, 0.005,   0.25),   # 0.05–0.5%: small brands
        ("moderate_rare", 0.005,  SELECTIVITY_RARE_MAX, 0.50),  # 0.5–3%: Sony/Dell/HP territory
    ]

    ground_truth: list[dict] = []
    query_id = 0

    def generate_queries_from_pool(pool, target, label):
        """Draw target queries from a filter pool. Returns list of GT dicts."""
        nonlocal query_id
        results = []
        if not pool:
            print(f"    WARNING: empty pool for '{label}', skipping.")
            return results

        n_filters    = len(pool)
        queries_each = min(
            GT_MAX_QUERIES_PER_FILTER,
            max(1, -(-target // n_filters))   # ceiling division
        )
        pool_shuffled = random.sample(pool, n_filters)
        count = 0

        for entry in pool_shuffled:
            if count >= target:
                break
            cand_idxs   = entry["candidate_idxs"]
            selectivity = entry["selectivity"]
            col         = entry["col"]
            val         = entry["value"]

            if len(cand_idxs) < K + 1:
                continue

            remaining = target - count
            n_draw    = min(queries_each, remaining, len(cand_idxs) - K)
            query_indices = random.sample(cand_idxs.tolist(), n_draw)

            for query_idx in query_indices:
                query_vec      = embeddings[query_idx]
                cand_idxs_excl = cand_idxs[cand_idxs != query_idx]
                cand_vecs      = embeddings[cand_idxs_excl]
                true_neighbors = exact_knn(query_vec, cand_vecs, cand_idxs_excl, K)

                results.append({
                    "query_id":       query_id,
                    "query_idx":      query_idx,
                    "filter_col":     col,
                    "filter_value":   val,
                    "selectivity":    round(selectivity, 6),
                    "zone":           "rare",
                    "candidate_idxs": cand_idxs.tolist(),
                    "true_neighbors": true_neighbors,
                })
                query_id += 1
                count    += 1
                if count >= target:
                    break

        return results

    # ── Generate rare zone (sub-tiered) ──────────────────────────────────
    print(f"\n  Zone 'rare' (sub-tiered, target={GT_QUERIES_PER_ZONE}):")
    rare_pool = by_zone["rare"]
    rare_total = 0
    for tier_name, sel_lo, sel_hi, fraction in RARE_SUBTIERS:
        tier_pool   = [e for e in rare_pool
                       if sel_lo <= e["selectivity"] < sel_hi]
        tier_target = max(1, round(GT_QUERIES_PER_ZONE * fraction))
        print(f"    {tier_name:15s}: {len(tier_pool):5d} filters  "
              f"sel=[{sel_lo*100:.3f}%,{sel_hi*100:.2f}%)  target={tier_target}")
        tier_results = generate_queries_from_pool(tier_pool, tier_target, tier_name)
        ground_truth.extend(tier_results)
        rare_total  += len(tier_results)
        print(f"      → generated {len(tier_results)} queries")
    print(f"    Total rare queries: {rare_total}")

    # ── Generate medium and common zones (unchanged logic) ────────────────
    for zone in ["medium", "common"]:
        pool = by_zone[zone]
        if not pool:
            print(f"WARNING: no filters in zone '{zone}'. Skipping.")
            continue

        n_filters    = len(pool)
        queries_each = min(
            GT_MAX_QUERIES_PER_FILTER,
            max(1, -(-GT_QUERIES_PER_ZONE // n_filters))
        )
        target       = GT_QUERIES_PER_ZONE
        pool_shuffled = random.sample(pool, n_filters)
        zone_count   = 0

        print(f"\n  Zone '{zone}': {n_filters} distinct filters, "
              f"~{queries_each} queries each (target {target})")

        for entry in pool_shuffled:
            if zone_count >= target:
                break

            col         = entry["col"]
            val         = entry["value"]
            selectivity = entry["selectivity"]
            cand_idxs   = entry["candidate_idxs"]

            if len(cand_idxs) < K + 1:
                continue

            remaining = target - zone_count
            n_draw    = min(queries_each, remaining, len(cand_idxs) - K)
            query_indices = random.sample(cand_idxs.tolist(), n_draw)

            for query_idx in query_indices:
                query_vec      = embeddings[query_idx]
                cand_idxs_excl = cand_idxs[cand_idxs != query_idx]
                cand_vecs      = embeddings[cand_idxs_excl]
                true_neighbors = exact_knn(query_vec, cand_vecs, cand_idxs_excl, K)

                ground_truth.append({
                    "query_id":       query_id,
                    "query_idx":      query_idx,
                    "filter_col":     col,
                    "filter_value":   val,
                    "selectivity":    round(selectivity, 6),
                    "zone":           zone,
                    "candidate_idxs": cand_idxs.tolist(),
                    "true_neighbors": true_neighbors,
                })
                query_id   += 1
                zone_count += 1
                if zone_count >= target:
                    break

        print(f"    Generated {zone_count} queries for zone '{zone}'")

    # ── Save ───────────────────────────────────────────────────────────────
    print(f"\nSaving {len(ground_truth)} ground truth entries to {GROUND_TRUTH} ...")
    with open(GROUND_TRUTH, "w") as f:
        json.dump(ground_truth, f, indent=2)

    # ── Summary ───────────────────────────────────────────────────────────
    zone_counts = defaultdict(int)
    for gt in ground_truth:
        zone_counts[gt["zone"]] += 1

    print(f"\nGround truth summary:")
    for zone in ["rare", "medium", "common"]:
        n = zone_counts[zone]
        if n:
            sels = [gt["selectivity"] for gt in ground_truth if gt["zone"] == zone]
            print(f"  {zone:6s}: {n:3d} queries  "
                  f"selectivity range [{min(sels)*100:.2f}% – {max(sels)*100:.2f}%]")
    print(f"\nDone. {GROUND_TRUTH}")


if __name__ == "__main__":
    main()
