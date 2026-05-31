"""
08_selectivity_expansion.py — Composite AND-filter ground truth expansion.

Problem it solves:
    The existing ground truth has only 5 distinct selectivity values in the
    3–17% medium zone (Car Electronics, Cell Phones, Home Audio, Camera & Photo,
    All Electronics).  The bandit's Q-table has 25 buckets covering this range,
    but only those 5 points are ever observed.  Q-values for all buckets between
    them are never directly trained.

    This script constructs composite AND filters:
        (brand = B) AND (main_cat = C)

    whose selectivity = |brand=B ∩ main_cat=C| / N, which naturally falls at
    intermediate selectivity values the single-column filters cannot reach.

    Example targets:
        HP × All Electronics          → ~1.08% × 16.92% ≈ varies (exact count used)
        Samsung × Cell Phones         → ~0.93% × 7.92%  ≈ varies
        Generic × Home Audio          → ~1.56% × 14.63% ≈ varies
        Sony × Camera & Photo         → ~1.69% × 16.79% ≈ varies

Run:
    python 08_selectivity_expansion.py

Prerequisites:
    01_prepare_data.py and 02_embed.py must have run (metadata + embeddings).

Output files:
    data/ground_truth_expanded.json   — NEW queries from composite AND filters only
    data/ground_truth_combined.json   — original GT + expanded GT merged

    Also prints:
        • Which (brand × main_cat) combinations were selected and their
          exact selectivities
        • Coverage plot of the selectivity axis before vs after expansion
        • Summary of new selectivity values added

Target selectivity windows filled:
    We aim for at least 2 combinations per window:
        [ 3–5%,  5–7%,  7–9%,  9–11%, 11–13%, 13–15% ]

    This fills the 3–17% gap that currently has only 5 data points with
    ~12 new data points, giving the bandit continuous coverage.

Composite filter semantics:
    For a query on (brand=B, main_cat=C), the candidate set is:
        cand_idxs = rows where brand==B AND main_cat==C

    This is semantically meaningful: a user filtering "Sony Camera & Photo
    products" expects Sony cameras/lenses/accessories, not Sony headphones.
    The embedding similarity within this narrower set is typically higher
    than within brand-only or category-only sets.

    IMPORTANT: candidate_idxs in ground_truth_expanded.json use a composite
    filter key: filter_col="brand+main_cat", filter_value="B||C" (pipe-separated).
    Consuming scripts (05_bandit_cbo.py, 07_item_audit.py) must be updated to
    support AND filtering.  See apply_filter() helper below for the reference
    implementation.

Query generation:
    Same as 03_ground_truth.py: exact brute-force kNN on the candidate subset
    (excluding query_idx), GT_QUERIES_PER_COMPOSITE per combination.
    Total new queries: n_selected_combinations × GT_QUERIES_PER_COMPOSITE.
"""

import json
import random
import numpy as np
import pandas as pd
from pathlib import Path
from collections import defaultdict
from tqdm import tqdm

from config import (
    EMBEDDINGS_NPY, METADATA_CSV, GROUND_TRUTH, DATA_DIR, RESULTS_DIR,
    K, RANDOM_SEED,
    SELECTIVITY_RARE_MAX, SELECTIVITY_MEDIUM_MAX,
)

random.seed(RANDOM_SEED + 13)
np.random.seed(RANDOM_SEED + 13)

# ── Configuration ──────────────────────────────────────────────────────────────

# Number of queries generated per selected composite filter.
# Keep modest: these are ADDITIONAL training points, not replacements.
GT_QUERIES_PER_COMPOSITE = 60

# How many composite combinations to pick per selectivity window.
COMBOS_PER_WINDOW = 2

# Target selectivity windows (half-open intervals [lo, hi)) in the medium zone.
# Chosen to fill the 3–17% gap with roughly 2-percentage-point resolution.
TARGET_WINDOWS = [
    (0.03, 0.05),   # 3–5%   : just above Car Electronics (3.16%)
    (0.05, 0.07),   # 5–7%   : between Car Electronics and Cell Phones
    (0.07, 0.09),   # 7–9%   : just below Cell Phones (7.92%)
    (0.09, 0.11),   # 9–11%  : just above Cell Phones
    (0.11, 0.13),   # 11–13% : between Cell Phones and Home Audio
    (0.13, 0.15),   # 13–15% : just below Home Audio (14.63%)
]

# We also add a window just above the rare/medium boundary to improve coverage
# at the hardest routing decision point (the 3% crossover).
BONUS_WINDOWS = [
    (0.025, 0.03),  # 2.5–3%: boundary zone — most critical for bandit routing
]

ALL_TARGET_WINDOWS = BONUS_WINDOWS + TARGET_WINDOWS

OUTPUT_EXPANDED = DATA_DIR / "ground_truth_expanded.json"
OUTPUT_COMBINED = DATA_DIR / "ground_truth_combined.json"


# ── Helpers ────────────────────────────────────────────────────────────────────

def exact_knn(
    query_vec: np.ndarray,
    candidate_vecs: np.ndarray,
    candidate_idxs: np.ndarray,
    k: int,
) -> list[int]:
    """Exact top-k nearest neighbours (cosine = dot product on L2-normed vecs)."""
    if len(candidate_idxs) < k:
        sims = candidate_vecs @ query_vec
        return candidate_idxs[np.argsort(-sims)].tolist()
    sims = candidate_vecs @ query_vec
    top_k_local = np.argpartition(-sims, k)[:k]
    top_k_local = top_k_local[np.argsort(-sims[top_k_local])]
    return candidate_idxs[top_k_local].tolist()


def apply_filter(meta: pd.DataFrame, filter_col: str, filter_value: str) -> np.ndarray:
    """
    Reference implementation for composite AND filter lookup.

    filter_col   = "brand+main_cat"       (composite key)
    filter_value = "Sony||Camera & Photo"  (pipe-separated values)

    Single-column filters (filter_col in ["brand","main_cat"]) are also
    supported for backward compatibility.
    """
    if "+" in filter_col and "||" in filter_value:
        cols = filter_col.split("+")
        vals = filter_value.split("||")
        assert len(cols) == len(vals), "filter_col/value column count mismatch"
        mask = pd.Series([True] * len(meta), index=meta.index)
        for col, val in zip(cols, vals):
            mask &= meta[col].astype(str).str.strip() == val.strip()
        return np.where(mask)[0].astype(np.int64)
    else:
        # Single-column filter (legacy)
        mask = meta[filter_col].astype(str).str.strip() == filter_value.strip()
        return np.where(mask)[0].astype(np.int64)


def zone_for(sel: float) -> str:
    if sel <= SELECTIVITY_RARE_MAX:
        return "rare"
    elif sel <= SELECTIVITY_MEDIUM_MAX:
        return "medium"
    return "common"


# ── Main ───────────────────────────────────────────────────────────────────────

def main():
    print("=" * 70)
    print("SELECTIVITY EXPANSION — Composite AND-filter ground truth")
    print("=" * 70)

    # ── Load ───────────────────────────────────────────────────────────────────
    print("\nLoading embeddings ...")
    embeddings = np.load(EMBEDDINGS_NPY).astype(np.float32)
    N = len(embeddings)
    print(f"  {N:,} × {embeddings.shape[1]}")

    print("Loading metadata ...")
    meta = pd.read_csv(METADATA_CSV)
    assert len(meta) == N, "Metadata/embedding count mismatch"

    print("Loading existing ground truth ...")
    with open(GROUND_TRUTH) as f:
        original_gt = json.load(f)
    existing_query_idxs = set(q["query_idx"] for q in original_gt)
    print(f"  Existing GT: {len(original_gt)} queries  "
          f"(using {len(existing_query_idxs)} distinct query items)")

    # ── Enumerate all (brand × main_cat) combinations ─────────────────────────
    print("\nEnumerating (brand × main_cat) combinations ...")

    # Build per-column indices first
    brand_idx:   dict[str, set[int]] = defaultdict(set)
    cat_idx:     dict[str, set[int]] = defaultdict(set)

    for row_i in range(N):
        row = meta.iloc[row_i]
        b = str(row.get("brand", "")).strip()
        c = str(row.get("main_cat", "")).strip()
        if b and b != "nan":
            brand_idx[b].add(row_i)
        if c and c != "nan":
            cat_idx[c].add(row_i)

    print(f"  {len(brand_idx):,} distinct brands  ×  {len(cat_idx):,} distinct categories")
    print(f"  = up to {len(brand_idx) * len(cat_idx):,} combinations; computing intersections ...")

    # We only care about combinations that fall in our target windows.
    # To avoid an O(brands × cats) full scan, we iterate by category (small set)
    # and for each brand that has any presence in that category, compute intersection.

    combo_entries: list[dict] = []   # {brand, main_cat, cand_idxs, selectivity, zone}

    main_cats = list(cat_idx.keys())

    for cat in tqdm(main_cats, desc="  Scanning categories"):
        cat_set = cat_idx[cat]
        for brand in brand_idx:
            brand_set = brand_idx[brand]
            intersection = brand_set & cat_set
            n = len(intersection)
            if n < K + 1:
                continue
            sel = n / N
            # Quick filter: only keep combinations in any target window
            in_target = any(lo <= sel < hi for (lo, hi) in ALL_TARGET_WINDOWS)
            if not in_target:
                continue
            combo_entries.append({
                "brand":      brand,
                "main_cat":   cat,
                "cand_idxs":  np.array(sorted(intersection), dtype=np.int64),
                "selectivity": sel,
                "zone":       zone_for(sel),
            })

    print(f"\n  Found {len(combo_entries):,} combinations in target windows")

    # ── Coverage summary before selection ─────────────────────────────────────
    print("\n  Selectivity distribution of candidates:")
    window_counts: dict[tuple, list] = {w: [] for w in ALL_TARGET_WINDOWS}
    for entry in combo_entries:
        for w in ALL_TARGET_WINDOWS:
            if w[0] <= entry["selectivity"] < w[1]:
                window_counts[w].append(entry)
                break

    for (lo, hi), entries in sorted(window_counts.items()):
        print(f"    [{lo*100:.1f}%–{hi*100:.1f}%): {len(entries):4d} combos  "
              f"(target: pick {COMBOS_PER_WINDOW})")

    # ── Select representative combinations per window ──────────────────────────
    print(f"\nSelecting {COMBOS_PER_WINDOW} combinations per window ...")
    selected_combos: list[dict] = []

    for (lo, hi), entries in sorted(window_counts.items()):
        if not entries:
            print(f"  ⚠️  [{lo*100:.1f}%–{hi*100:.1f}%): NO candidates found — window skipped.")
            continue

        # Prefer combinations with:
        # 1. Recognizable brands (longer names, more real-world meaning)
        # 2. Good coverage (more items = more query diversity)
        # Sort by candidate count descending, then pick top COMBOS_PER_WINDOW.
        entries_sorted = sorted(entries, key=lambda e: len(e["cand_idxs"]), reverse=True)
        picks          = entries_sorted[:COMBOS_PER_WINDOW]

        for p in picks:
            selected_combos.append(p)
            print(f"  [{lo*100:.1f}%–{hi*100:.1f}%)  brand='{p['brand']}'  "
                  f"cat='{p['main_cat']}'  "
                  f"sel={p['selectivity']*100:.3f}%  "
                  f"n_items={len(p['cand_idxs'])}")

    print(f"\n  Selected {len(selected_combos)} composite filters total")

    # ── Generate ground truth for selected combinations ────────────────────────
    print(f"\nGenerating {GT_QUERIES_PER_COMPOSITE} queries per combination ...")
    expanded_gt: list[dict] = []
    query_id = len(original_gt)   # continue numbering from existing GT

    for combo in tqdm(selected_combos, desc="  Combos"):
        brand     = combo["brand"]
        main_cat  = combo["main_cat"]
        cand_idxs = combo["cand_idxs"]
        sel       = combo["selectivity"]
        zone      = combo["zone"]

        # Candidate items not already used as GT query items
        available = [i for i in cand_idxs.tolist()
                     if i not in existing_query_idxs]
        if len(available) < K + 1:
            print(f"  ⚠️  Skipping {brand} × {main_cat}: only {len(available)} "
                  f"non-GT-query candidates (need ≥{K+1})")
            continue

        n_draw = min(GT_QUERIES_PER_COMPOSITE, len(available) - K)
        query_indices = random.sample(available, n_draw)

        for query_idx in query_indices:
            query_vec      = embeddings[query_idx]
            cand_excl      = cand_idxs[cand_idxs != query_idx]
            cand_vecs      = embeddings[cand_excl]
            true_neighbors = exact_knn(query_vec, cand_vecs, cand_excl, K)

            expanded_gt.append({
                "query_id":       query_id,
                "query_idx":      int(query_idx),
                # Composite filter key — consuming scripts must handle "+" separator
                "filter_col":     "brand+main_cat",
                "filter_value":   f"{brand}||{main_cat}",
                # Individual columns stored for human readability
                "filter_brand":   brand,
                "filter_main_cat":main_cat,
                "selectivity":    round(sel, 6),
                "zone":           zone,
                # candidate_idxs already excludes query_idx
                "candidate_idxs": cand_excl.tolist(),
                "true_neighbors": true_neighbors,
            })
            query_id += 1

    print(f"\n  Generated {len(expanded_gt)} new ground truth queries")

    # ── Save expanded GT ───────────────────────────────────────────────────────
    print(f"\nSaving expanded GT to {OUTPUT_EXPANDED} ...")
    with open(OUTPUT_EXPANDED, "w") as f:
        json.dump(expanded_gt, f, indent=2)

    # ── Build + save combined GT ───────────────────────────────────────────────
    combined_gt = original_gt + expanded_gt
    print(f"Saving combined GT to {OUTPUT_COMBINED} ...")
    print(f"  Original: {len(original_gt)}  +  Expanded: {len(expanded_gt)}  "
          f"=  Combined: {len(combined_gt)}")
    with open(OUTPUT_COMBINED, "w") as f:
        json.dump(combined_gt, f, indent=2)

    # ── Coverage comparison ────────────────────────────────────────────────────
    print("\n" + "=" * 70)
    print("SELECTIVITY COVERAGE — Before vs After")
    print("=" * 70)

    orig_sels = sorted(set(round(q["selectivity"] * 100, 3) for q in original_gt))
    new_sels  = sorted(set(round(q["selectivity"] * 100, 3) for q in expanded_gt))
    all_sels  = sorted(set(orig_sels + new_sels))

    print(f"\n  Original GT: {len(orig_sels)} distinct selectivity values")
    print(f"  Expanded GT: {len(new_sels)} new distinct selectivity values")
    print(f"  Combined GT: {len(all_sels)} total distinct selectivity values")

    print(f"\n  Medium-zone coverage (3–17%):")
    medium_orig = [s for s in orig_sels if 3.0 <= s <= 17.0]
    medium_new  = [s for s in new_sels  if 3.0 <= s <= 17.0]
    print(f"    Before: {len(medium_orig)} values  → {medium_orig}")
    print(f"    Added:  {len(medium_new)} values  → {sorted(medium_new)}")

    print(f"\n  Boundary zone (2.5–3.5%):")
    bndry_orig = [s for s in orig_sels if 2.5 <= s <= 3.5]
    bndry_new  = [s for s in new_sels  if 2.5 <= s <= 3.5]
    print(f"    Before: {bndry_orig}")
    print(f"    Added:  {sorted(bndry_new)}")

    # Zone breakdown of combined GT
    print(f"\n  Combined GT zone breakdown:")
    zone_counts: dict[str, int] = defaultdict(int)
    for q in combined_gt:
        zone_counts[q["zone"]] += 1
    for z in ["rare", "medium", "common"]:
        print(f"    {z:6s}: {zone_counts[z]:5d} queries")

    print("\n" + "=" * 70)
    print("NEXT STEPS")
    print("=" * 70)
    print("""
  To train the bandit on the expanded ground truth:

  Option A — Retrain on combined GT (recommended):
      In config.py, temporarily add:
          GROUND_TRUTH_COMBINED = DATA_DIR / "ground_truth_combined.json"
      Then modify 05_bandit_cbo.py to load GROUND_TRUTH_COMBINED instead of
      GROUND_TRUTH, and re-run:
          python 05_bandit_cbo.py

  Option B — Retrain on expanded GT only:
      Load ground_truth_expanded.json in 05_bandit_cbo.py to test whether
      the new composite filters alone train a useful policy.

  Option C — Run 04_baselines.py on expanded GT first:
      python 04_baselines.py   # (need to modify it to read expanded GT)
      This gives baseline recall numbers for the new selectivity points,
      confirming the composite filters are semantically valid before
      bandit training.

  IMPORTANT — composite filter support in consuming scripts:
      Scripts 04, 05, 07 currently assume single-column filters
      (filter_col in ["brand","main_cat"]).  Before running them on
      ground_truth_expanded.json, update their candidate-set construction:

          # Replace single-column lookup:
          cand_idxs = np.array([i for i, v in enumerate(meta[col]) if v == val])

          # With composite-aware lookup (reference: apply_filter() in this script):
          from 08_selectivity_expansion import apply_filter
          cand_idxs = apply_filter(meta, filter_col, filter_value)

      The apply_filter() function handles both "brand+main_cat" / "Sony||Camera"
      composite keys and legacy single-column keys transparently.
""")
    print("Done.")


if __name__ == "__main__":
    main()
