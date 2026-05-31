"""
00_verify_alignment.py — Verify that embeddings[i] corresponds to metadata.iloc[i].

Run FIRST before any other script. If alignment is broken, every recall
number in the experiment is meaningless.

Method:
    For 10 random probe products, retrieve their top-5 nearest neighbours
    by cosine similarity and print them. A human can then confirm:
      - Neighbours are in the same product category / brand as the probe.
      - They are NOT random unrelated items.

    Also checks:
      - Vector count matches metadata row count.
      - All embeddings are unit-norm (required for inner-product = cosine).
      - A few known-brand filters produce the right candidate indices.

Usage:
    python 00_verify_alignment.py
"""

import numpy as np
import pandas as pd
from pathlib import Path

from config import EMBEDDINGS_NPY, METADATA_CSV, RANDOM_SEED

np.random.seed(RANDOM_SEED)

PROBE_COUNT = 10    # number of random products to inspect
TOP_K       = 5     # neighbours to show per probe


def main():
    print("=" * 70)
    print("ALIGNMENT VERIFICATION")
    print("=" * 70)

    # ── Load ──────────────────────────────────────────────────────────────
    print(f"\n[1] Loading embeddings from {EMBEDDINGS_NPY} ...")
    embeddings = np.load(EMBEDDINGS_NPY).astype(np.float32)
    N, D = embeddings.shape
    print(f"    Shape: {N:,} × {D}")

    print(f"\n[2] Loading metadata from {METADATA_CSV} ...")
    meta = pd.read_csv(METADATA_CSV)
    print(f"    Rows: {len(meta):,}")

    # ── Check 1: count match ──────────────────────────────────────────────
    print(f"\n[CHECK 1] Embedding count == metadata row count ...")
    if N != len(meta):
        print(f"  ❌ MISMATCH: {N} embeddings vs {len(meta)} metadata rows. STOP.")
        return
    print(f"  ✅ Both have {N:,} rows.")

    # ── Check 2: L2 normalisation ─────────────────────────────────────────
    print(f"\n[CHECK 2] All embeddings are unit-norm (required for cosine = dot-product) ...")
    norms = np.linalg.norm(embeddings, axis=1)
    max_deviation = float(np.max(np.abs(norms - 1.0)))
    mean_norm     = float(norms.mean())
    print(f"    Mean norm:      {mean_norm:.6f}  (expected 1.0)")
    print(f"    Max |norm-1.0|: {max_deviation:.6f}  (expected ~0)")
    if max_deviation > 0.01:
        print(f"  ❌ EMBEDDINGS ARE NOT UNIT-NORM. Cosine similarity will be wrong.")
        print(f"     Run: embeddings = embeddings / np.linalg.norm(embeddings, axis=1, keepdims=True)")
        print(f"     Then save: np.save(EMBEDDINGS_NPY, embeddings)")
    else:
        print(f"  ✅ Unit-norm check passed (max deviation {max_deviation:.2e})")

    # ── Check 3: semantic nearest-neighbour sanity ────────────────────────
    print(f"\n[CHECK 3] Semantic nearest-neighbour sanity check ...")
    print(f"    (For {PROBE_COUNT} random products, print top-{TOP_K} neighbours.)")
    print(f"    Neighbours should be semantically similar — same brand / category.")
    print()

    probe_idxs = np.random.choice(N, size=PROBE_COUNT, replace=False)

    # Batch cosine similarity: (N, D) @ (D, PROBE_COUNT) → (N, PROBE_COUNT)
    # For large N this is ~2GB operation; do probes one-by-one to avoid OOM.
    for rank, idx in enumerate(probe_idxs, 1):
        probe_vec = embeddings[idx]                    # (D,)
        sims      = embeddings @ probe_vec             # (N,)
        sims[idx] = -1.0                               # exclude self
        top_local = np.argpartition(-sims, TOP_K)[:TOP_K]
        top_local = top_local[np.argsort(-sims[top_local])]

        probe_row = meta.iloc[idx]
        print(f"  Probe {rank:2d}  [idx={idx}]")
        print(f"    title    : {str(probe_row.get('title', probe_row.get('product_title', '(no title)')))[:80]}")
        print(f"    brand    : {probe_row.get('brand', '?')}")
        print(f"    main_cat : {probe_row.get('main_cat', '?')}")
        print(f"    Neighbours:")
        for nbr_rank, nbr_idx in enumerate(top_local, 1):
            nbr = meta.iloc[nbr_idx]
            sim = sims[nbr_idx]
            print(f"      {nbr_rank}. [sim={sim:.4f}]  "
                  f"{str(nbr.get('title', nbr.get('product_title', '?')))[:60]}  "
                  f"| brand={nbr.get('brand','?')}  cat={nbr.get('main_cat','?')}")
        print()

    # ── Check 4: filter index spot-check ─────────────────────────────────
    print(f"\n[CHECK 4] Filter index spot-check ...")
    print(f"    Pick a brand with ~1% selectivity and verify the right products come up.")
    # Find a brand filter with 0.5% < selectivity < 2%
    brand_counts = meta["brand"].value_counts()
    candidates   = brand_counts[(brand_counts / N > 0.005) & (brand_counts / N < 0.02)]
    if candidates.empty:
        print("    (No brand with 0.5–2% selectivity found — skipping)")
    else:
        test_brand  = candidates.index[0]
        brand_idxs  = meta[meta["brand"] == test_brand].index.tolist()
        selectivity = len(brand_idxs) / N
        probe_idx   = brand_idxs[0]
        probe_title = str(meta.iloc[probe_idx].get("title",
                          meta.iloc[probe_idx].get("product_title", "?")))[:60]
        print(f"    Brand '{test_brand}': {len(brand_idxs)} products "
              f"(selectivity={selectivity*100:.2f}%)")
        print(f"    Probe: [idx={probe_idx}] '{probe_title}'")
        print(f"    All {min(5, len(brand_idxs))} products in this brand filter:")
        for i in brand_idxs[:5]:
            t = str(meta.iloc[i].get("title", meta.iloc[i].get("product_title", "?")))[:60]
            print(f"      [{i}] {t}")
        print()
        # Verify: embeddings[brand_idxs] should cluster together
        brand_vecs   = embeddings[brand_idxs[:20]]   # first 20
        mean_intra   = float((brand_vecs @ brand_vecs.T).mean())
        random_idxs  = np.random.choice(N, size=20, replace=False)
        random_vecs  = embeddings[random_idxs]
        mean_cross   = float((brand_vecs @ random_vecs.T).mean())
        print(f"    Intra-brand mean cosine sim:  {mean_intra:.4f}")
        print(f"    Brand vs random mean cosine:  {mean_cross:.4f}")
        if mean_intra > mean_cross + 0.05:
            print(f"  ✅ Brand products cluster together — alignment looks correct.")
        else:
            print(f"  ⚠️  Brand products don't cluster. May indicate alignment issue "
                  f"or very heterogeneous brand.")

    print("\n" + "=" * 70)
    print("ALIGNMENT VERIFICATION COMPLETE")
    print("If all checks passed and neighbours look semantically correct,")
    print("the embedding–metadata alignment is valid.")
    print("=" * 70)


if __name__ == "__main__":
    main()
