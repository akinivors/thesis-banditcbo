"""
07_item_audit.py — Held-out item-level behavioral audit.

Purpose:
    Verify that the recall metrics in 04/05 benchmarks reflect genuine semantic
    quality — not just index numbers matching.  For each audit query, every
    strategy's returned items are recorded with:
        • cosine similarity to the query vector
        • full metadata (title, brand, main_cat)
        • filter compliance (does the item actually satisfy the predicate?)
        • true-neighbor rank  (was it the 1st, 5th, or 11th best match?)
        • missed true-neighbors (which top-10 items each strategy failed to return)

    The output JSON is designed to be sent to a human/LLM analyst for
    item-by-item review and used as thesis evidence that recall numbers are
    semantically meaningful.

Run:
    python 07_item_audit.py

Prerequisites:
    Run 01 → 04 first (embeddings, metadata, HNSW index must exist).
    05_bandit_cbo.py is NOT required — this script calls bandit routing
    directly via a fresh BanditCBO instance loaded from config.

Output:
    results/item_audit.json    — full per-query, per-strategy item details
    results/item_audit_summary.txt  — human-readable summary printed + saved

Design decisions:
    • 10 queries per zone (rare / medium / common) = 30 audit queries total.
    • Query items are drawn from filter groups NOT used as query_idx in the
      existing ground truth → true held-out evaluation.
    • For each audit query, true neighbors are computed fresh via exact kNN on
      the filter-matching candidate set (excluding query_idx).
    • Bandit is run with use_true_selectivity=True (oracle mode) to test the
      routing policy in isolation from estimator noise.
    • Strategies audited: pre_filter, post_filter, bitmap, bandit_softmax,
      bandit_epsilon_greedy.
"""

import json
import time
import random
import numpy as np
import pandas as pd
import faiss
from pathlib import Path
from collections import defaultdict
from tqdm import tqdm

from config import (
    EMBEDDINGS_NPY, METADATA_CSV, GROUND_TRUTH, HNSW_INDEX,
    RESULTS_DIR, DATA_DIR,
    K, EMBEDDING_DIM, HNSW_EF_SEARCH, HNSW_SPACE, HNSW_M,
    SELECTIVITY_RARE_MAX, SELECTIVITY_MEDIUM_MAX,
    RANDOM_SEED,
    FILTER_COLUMNS,
)

# ── Reuse strategy implementations from 04_baselines ──────────────────────────
# We inline minimal versions here to keep the audit self-contained.

random.seed(RANDOM_SEED + 7)   # different seed from GT generation → different queries
np.random.seed(RANDOM_SEED + 7)

AUDIT_QUERIES_PER_ZONE = 10    # 10 per zone × 3 zones = 30 total audit queries
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

ITEM_AUDIT_JSON = RESULTS_DIR / "item_audit.json"
ITEM_AUDIT_TXT  = RESULTS_DIR / "item_audit_summary.txt"


# ── Helpers ────────────────────────────────────────────────────────────────────

def exact_knn_with_sims(
    query_vec: np.ndarray,
    candidate_vecs: np.ndarray,
    candidate_idxs: np.ndarray,
    k: int,
) -> tuple[list[int], list[float]]:
    """
    Returns (top_k_global_indices, top_k_similarities).
    candidate_idxs must already exclude the query item itself.
    """
    if len(candidate_idxs) == 0:
        return [], []
    sims = candidate_vecs @ query_vec          # (M,)
    actual_k = min(k, len(candidate_idxs))
    if actual_k < len(candidate_idxs):
        top_local = np.argpartition(-sims, actual_k)[:actual_k]
        top_local = top_local[np.argsort(-sims[top_local])]
    else:
        top_local = np.argsort(-sims)
    return candidate_idxs[top_local].tolist(), sims[top_local].tolist()


def post_filter_run(
    index,
    query_vec: np.ndarray,
    candidate_set: set[int],
    k: int,
    embeddings: np.ndarray,
) -> tuple[list[int], list[float], float]:
    """Returns (indices, sims, latency_ms)."""
    N = index.ntotal
    sel = len(candidate_set) / N if N > 0 else 1.0
    sel = max(sel, 1e-6)
    ef = min(max(512, int(3.0 * k / sel)), 8192)
    params = faiss.SearchParametersHNSW()
    params.efSearch = ef
    qv = np.ascontiguousarray(query_vec.reshape(1, -1).astype(np.float32))
    t0 = time.perf_counter()
    D, I = index.search(qv, min(ef, N), params=params)
    t1 = time.perf_counter()
    filtered = [int(i) for i in I[0] if i >= 0 and int(i) in candidate_set][:k]
    sims = [float(embeddings[idx] @ query_vec) for idx in filtered]
    return filtered, sims, (t1 - t0) * 1000.0


def pre_filter_run(
    embeddings: np.ndarray,
    query_vec: np.ndarray,
    candidate_idxs: np.ndarray,
    k: int,
) -> tuple[list[int], list[float], float]:
    """Returns (indices, sims, latency_ms)."""
    t0 = time.perf_counter()
    if len(candidate_idxs) == 0:
        return [], [], (time.perf_counter() - t0) * 1000.0
    cand_vecs = embeddings[candidate_idxs]
    sims_all  = cand_vecs @ query_vec
    actual_k  = min(k, len(candidate_idxs))
    if actual_k < len(candidate_idxs):
        top_local = np.argpartition(-sims_all, actual_k)[:actual_k]
        top_local = top_local[np.argsort(-sims_all[top_local])]
    else:
        top_local = np.argsort(-sims_all)
    indices = candidate_idxs[top_local].tolist()
    sims    = sims_all[top_local].tolist()
    t1 = time.perf_counter()
    return indices, sims, (t1 - t0) * 1000.0


def bitmap_filter_run(
    index,
    query_vec: np.ndarray,
    candidate_idxs: np.ndarray,
    k: int,
    selectivity: float,
    embeddings: np.ndarray,
) -> tuple[list[int], list[float], float]:
    """Returns (indices, sims, latency_ms) using FAISS IDSelectorBitmap."""
    N = index.ntotal
    bool_mask = np.zeros(N, dtype=np.uint8)
    bool_mask[candidate_idxs] = 1
    bm = np.packbits(bool_mask, bitorder='little')
    sel_obj = faiss.IDSelectorBitmap(N, faiss.swig_ptr(bm))
    ef = min(max(512, int(3.0 * k / max(selectivity, 1e-6))), 8192)
    params = faiss.SearchParametersHNSW()
    params.efSearch = ef
    params.sel = sel_obj
    qv = np.ascontiguousarray(query_vec.reshape(1, -1).astype(np.float32))
    t0 = time.perf_counter()
    D, I = index.search(qv, k, params=params)
    t1 = time.perf_counter()
    indices = [int(i) for i in I[0] if i >= 0]
    sims    = [float(embeddings[idx] @ query_vec) for idx in indices]
    return indices, sims, (t1 - t0) * 1000.0


# ── Bandit routing (lightweight, uses Q-values if available) ──────────────────

def load_bandit_runner():
    """
    Import BanditCBORunner from 05_bandit_cbo.  If the file is not importable
    (e.g., missing optional dependencies), return None and skip bandit audits.
    """
    try:
        import importlib.util, sys
        spec = importlib.util.spec_from_file_location(
            "bandit_cbo_module",
            Path(__file__).parent / "05_bandit_cbo.py"
        )
        mod = importlib.util.load_module_from_spec(spec) if hasattr(importlib.util, "load_module_from_spec") else None
        # Simpler import path:
        sys.path.insert(0, str(Path(__file__).parent))
        from bandit_cbo_05 import BanditCBORunner  # type: ignore
        return BanditCBORunner
    except Exception:
        try:
            import sys
            sys.path.insert(0, str(Path(__file__).parent))
            # Try direct name
            import importlib
            m = importlib.import_module("05_bandit_cbo".replace("-", "_"))
            return getattr(m, "BanditCBORunner", None)
        except Exception as e:
            print(f"  ⚠️  Could not import BanditCBORunner: {e}")
            print(f"      Bandit arms will be skipped in audit.")
            return None


def run_bandit_arm(
    runner,
    query_vec: np.ndarray,
    cand_idxs: np.ndarray,
    k: int,
    true_selectivity: float,
    embeddings: np.ndarray,
) -> tuple[str, list[int], list[float], float]:
    """
    Run one bandit query. Returns (arm_chosen, indices, sims, latency_ms).
    """
    t0 = time.perf_counter()
    result = runner.query(query_vec, cand_idxs, k=k, true_selectivity=true_selectivity)
    t1 = time.perf_counter()
    indices = result["retrieved"]
    sims    = [float(embeddings[idx] @ query_vec) for idx in indices]
    return result["arm"], indices, sims, (t1 - t0) * 1000.0


# ── Result formatting ──────────────────────────────────────────────────────────

def format_item(
    rank: int,
    idx: int,
    sim: float,
    meta: pd.DataFrame,
    filter_col: str,
    filter_value: str,
    true_neighbor_rank: int | None,
) -> dict:
    row = meta.iloc[idx]
    title    = str(row.get("title", row.get("product_title", "unknown")))[:120]
    brand    = str(row.get("brand", "?"))
    main_cat = str(row.get("main_cat", "?"))
    satisfies = (str(row.get(filter_col, "")).strip() == filter_value.strip())
    return {
        "rank":               rank,
        "idx":                idx,
        "sim":                round(float(sim), 5),
        "title":              title,
        "brand":              brand,
        "main_cat":           main_cat,
        "satisfies_filter":   satisfies,
        "true_neighbor_rank": true_neighbor_rank,   # None if not a true neighbor
    }


def build_strategy_block(
    strategy_name: str,
    indices: list[int],
    sims: list[float],
    latency_ms: float,
    true_neighbor_set: dict[int, int],   # {global_idx: rank_in_true_neighbors}
    all_true_neighbors: list[int],
    meta: pd.DataFrame,
    filter_col: str,
    filter_value: str,
    k: int,
) -> dict:
    """
    Build the per-strategy result block for one audit query.
    true_neighbor_set: maps global idx → 1-based rank among true top-K.
    all_true_neighbors: ordered list of true top-K indices (for missed analysis).
    """
    returned_items = []
    for rank, (idx, sim) in enumerate(zip(indices, sims), start=1):
        tn_rank = true_neighbor_set.get(idx, None)
        returned_items.append(format_item(
            rank, idx, sim, meta, filter_col, filter_value, tn_rank))

    hits     = sum(1 for idx in indices[:k] if idx in true_neighbor_set)
    recall   = hits / k if k > 0 else 0.0
    n_filter_violations = sum(1 for item in returned_items if not item["satisfies_filter"])

    # Items in true top-K that were NOT returned
    returned_set = set(indices[:k])
    missed = []
    for tn_rank, tn_idx in enumerate(all_true_neighbors[:k], start=1):
        if tn_idx not in returned_set:
            row = meta.iloc[tn_idx]
            missed.append({
                "true_neighbor_rank": tn_rank,
                "idx":                tn_idx,
                "title":              str(row.get("title", row.get("product_title", "?")))[:120],
                "brand":              str(row.get("brand", "?")),
                "main_cat":           str(row.get("main_cat", "?")),
            })

    sim_values = [item["sim"] for item in returned_items]
    return {
        "strategy":            strategy_name,
        "latency_ms":          round(latency_ms, 4),
        "recall_at_k":         round(recall, 4),
        "n_results":           len(indices),
        "n_filter_violations": n_filter_violations,
        "sim_stats": {
            "min":  round(min(sim_values), 5) if sim_values else None,
            "max":  round(max(sim_values), 5) if sim_values else None,
            "mean": round(sum(sim_values) / len(sim_values), 5) if sim_values else None,
            "drop_1_to_k": round(
                sim_values[0] - sim_values[-1], 5
            ) if len(sim_values) >= 2 else None,
        },
        "returned_items":          returned_items,
        "missed_true_neighbors":   missed,
    }


# ── Filter index builder ───────────────────────────────────────────────────────

def build_filter_index_single(meta: pd.DataFrame, col: str) -> dict[str, np.ndarray]:
    idx_by_value: dict[str, list[int]] = defaultdict(list)
    for row_idx, val in zip(meta["idx"], meta[col]):
        if pd.notna(val) and str(val).strip():
            idx_by_value[str(val).strip()].append(int(row_idx))
    return {v: np.array(idxs) for v, idxs in idx_by_value.items()}


def zone_for(sel: float) -> str:
    if sel <= SELECTIVITY_RARE_MAX:
        return "rare"
    elif sel <= SELECTIVITY_MEDIUM_MAX:
        return "medium"
    return "common"


# ── Main ───────────────────────────────────────────────────────────────────────

def main():
    print("=" * 70)
    print("ITEM-LEVEL AUDIT")
    print("=" * 70)

    # ── Load data ──────────────────────────────────────────────────────────────
    print("\nLoading embeddings ...")
    embeddings = np.load(EMBEDDINGS_NPY).astype(np.float32)
    N = len(embeddings)
    print(f"  {N:,} vectors  dim={embeddings.shape[1]}")

    print("Loading metadata ...")
    meta = pd.read_csv(METADATA_CSV)
    assert len(meta) == N

    print("Loading existing ground truth (to avoid reusing query items) ...")
    with open(GROUND_TRUTH) as f:
        gt_queries = json.load(f)
    existing_query_idxs = set(q["query_idx"] for q in gt_queries)
    print(f"  {len(existing_query_idxs)} existing query items → will exclude from audit")

    print("Loading HNSW index ...")
    index = faiss.read_index(str(HNSW_INDEX))
    print(f"  Index loaded. ntotal={index.ntotal:,}")

    # ── Build filter pools per zone (single-column, same as GT script) ────────
    print("\nBuilding filter pools ...")
    filter_entries: list[dict] = []
    for col in FILTER_COLUMNS:
        idx_map = build_filter_index_single(meta, col)
        for val, cand_idxs in idx_map.items():
            sel = len(cand_idxs) / N
            if len(cand_idxs) < K + 1:
                continue
            filter_entries.append({
                "col":            col,
                "value":          val,
                "selectivity":    sel,
                "zone":           zone_for(sel),
                "candidate_idxs": cand_idxs,
            })

    by_zone: dict[str, list] = defaultdict(list)
    for e in filter_entries:
        by_zone[e["zone"]].append(e)

    print(f"  rare={len(by_zone['rare'])}  medium={len(by_zone['medium'])}  "
          f"common={len(by_zone['common'])} filter groups available")

    # ── Load bandit runners (softmax + epsilon_greedy) ─────────────────────────
    print("\nInitialising Bandit-CBO runners ...")
    bandit_runners: dict[str, object] = {}
    try:
        import sys, importlib.util, traceback
        sys.path.insert(0, str(Path(__file__).parent))

        # Dynamic import of 05_bandit_cbo.py.
        # File name starts with a digit so regular `import` won't work;
        # importlib.util lets us load it by path.
        _bandit_path = Path(__file__).parent / "05_bandit_cbo.py"
        if not _bandit_path.exists():
            raise FileNotFoundError(f"05_bandit_cbo.py not found at {_bandit_path}")

        spec = importlib.util.spec_from_file_location("bandit_cbo_mod", _bandit_path)
        bandit_mod = importlib.util.module_from_spec(spec)
        # Register in sys.modules BEFORE exec so any internal relative imports resolve
        sys.modules["bandit_cbo_mod"] = bandit_mod
        spec.loader.exec_module(bandit_mod)

        BanditCBORunner = bandit_mod.BanditCBORunner
        # Signature: BanditCBORunner(embeddings, index, N, mode=...)
        bandit_runners["bandit_softmax"]        = BanditCBORunner(embeddings, index, N, mode="softmax")
        bandit_runners["bandit_epsilon_greedy"] = BanditCBORunner(embeddings, index, N, mode="epsilon_greedy")
        print(f"  Loaded: {list(bandit_runners.keys())}")
    except Exception as ex:
        print(f"  ⚠️  Could not load BanditCBORunner: {ex}")
        traceback.print_exc()
        print(f"      Bandit strategies will be skipped.")

    # ── Select audit queries ───────────────────────────────────────────────────
    print("\nSelecting audit queries ...")

    audit_queries: list[dict] = []

    # Strategy: for each zone, pick AUDIT_QUERIES_PER_ZONE queries.
    # Rare zone: 1 query per filter group (many groups available, keep diverse).
    # Medium/common zones: few filter groups exist, so allow multiple queries
    # per group (up to MAX_PER_FILTER) to reach the target count.
    MAX_PER_FILTER_RARE   = 1
    MAX_PER_FILTER_MEDIUM = 4   # 5 medium filters × 4 = up to 20 queries
    MAX_PER_FILTER_COMMON = 10  # 1 common filter × 10 = up to 10 queries

    def select_queries_for_zone(zone: str, target: int) -> list[dict]:
        pool = by_zone[zone].copy()
        random.shuffle(pool)
        max_per = {
            "rare":   MAX_PER_FILTER_RARE,
            "medium": MAX_PER_FILTER_MEDIUM,
            "common": MAX_PER_FILTER_COMMON,
        }[zone]

        selected = []
        for entry in pool:
            if len(selected) >= target:
                break
            cand_idxs   = entry["candidate_idxs"]
            col         = entry["col"]
            val         = entry["value"]
            sel         = entry["selectivity"]

            # Available query items: in candidate set, not already used as GT query,
            # and not already chosen as an audit query in this run.
            used_in_audit = set(q["query_idx"] for q in selected)
            available = [i for i in cand_idxs.tolist()
                         if i not in existing_query_idxs and i not in used_in_audit]
            if len(available) < 1:
                continue

            # How many queries to draw from this filter group
            n_draw = min(max_per, target - len(selected), len(available))

            query_indices = random.sample(available, n_draw)
            for query_idx in query_indices:
                cand_excl = cand_idxs[cand_idxs != query_idx]
                if len(cand_excl) < K:
                    continue

                # Compute true neighbors fresh for this held-out query
                query_vec     = embeddings[query_idx]
                cand_vecs     = embeddings[cand_excl]
                true_nbrs, true_sims = exact_knn_with_sims(
                    query_vec, cand_vecs, cand_excl, K)

                selected.append({
                    "query_idx":        query_idx,
                    "filter_col":       col,
                    "filter_value":     val,
                    "selectivity":      round(sel, 6),
                    "zone":             zone,
                    "candidate_idxs":   cand_excl.tolist(),
                    "true_neighbors":   true_nbrs,
                    "true_sims":        [round(s, 5) for s in true_sims],
                })
        return selected

    for zone in ["rare", "medium", "common"]:
        zone_queries = select_queries_for_zone(zone, AUDIT_QUERIES_PER_ZONE)
        print(f"  {zone:6s}: {len(zone_queries)} audit queries selected")
        audit_queries.extend(zone_queries)

    print(f"  Total audit queries: {len(audit_queries)}")

    # ── Run all strategies on every audit query ────────────────────────────────
    print("\nRunning audit ...")
    audit_results = []

    for q_num, aq in enumerate(tqdm(audit_queries, desc="  Audit queries")):
        query_idx    = aq["query_idx"]
        query_vec    = embeddings[query_idx].copy()
        cand_idxs    = np.array(aq["candidate_idxs"])
        candidate_set= set(cand_idxs.tolist())
        filter_col   = aq["filter_col"]
        filter_value = aq["filter_value"]
        true_nbrs    = aq["true_neighbors"]
        true_sims    = aq["true_sims"]
        selectivity  = aq["selectivity"]
        zone         = aq["zone"]

        # Map true neighbor global idx → 1-based rank
        true_neighbor_set = {idx: rank for rank, idx in enumerate(true_nbrs, start=1)}

        # Query metadata
        qrow = meta.iloc[query_idx]
        query_meta = {
            "title":    str(qrow.get("title", qrow.get("product_title", "?")))[:120],
            "brand":    str(qrow.get("brand", "?")),
            "main_cat": str(qrow.get("main_cat", "?")),
        }

        # True neighbors formatted
        true_items_formatted = []
        for tn_rank, (tn_idx, tn_sim) in enumerate(zip(true_nbrs, true_sims), start=1):
            true_items_formatted.append(
                format_item(tn_rank, tn_idx, tn_sim, meta, filter_col, filter_value,
                            true_neighbor_rank=tn_rank))

        strategy_blocks: dict[str, dict] = {}

        # 1. Pre-filter
        pf_idx, pf_sims, pf_lat = pre_filter_run(embeddings, query_vec, cand_idxs, K)
        strategy_blocks["pre_filter"] = build_strategy_block(
            "pre_filter", pf_idx, pf_sims, pf_lat,
            true_neighbor_set, true_nbrs, meta, filter_col, filter_value, K)

        # 2. Post-filter
        po_idx, po_sims, po_lat = post_filter_run(
            index, query_vec, candidate_set, K, embeddings)
        strategy_blocks["post_filter"] = build_strategy_block(
            "post_filter", po_idx, po_sims, po_lat,
            true_neighbor_set, true_nbrs, meta, filter_col, filter_value, K)

        # 3. Bitmap pre-filter (FAISS IDSelectorBitmap)
        bm_idx, bm_sims, bm_lat = bitmap_filter_run(
            index, query_vec, cand_idxs, K, selectivity, embeddings)
        strategy_blocks["bitmap"] = build_strategy_block(
            "bitmap", bm_idx, bm_sims, bm_lat,
            true_neighbor_set, true_nbrs, meta, filter_col, filter_value, K)

        # 4. Bandit strategies
        for strategy_name, runner in bandit_runners.items():
            try:
                arm, b_idx, b_sims, b_lat = run_bandit_arm(
                    runner, query_vec, cand_idxs, K, selectivity, embeddings)
                block = build_strategy_block(
                    strategy_name, b_idx, b_sims, b_lat,
                    true_neighbor_set, true_nbrs, meta, filter_col, filter_value, K)
                block["arm_chosen"] = arm
                strategy_blocks[strategy_name] = block
            except Exception as ex:
                strategy_blocks[strategy_name] = {"error": str(ex)}

        audit_results.append({
            "audit_id":        q_num,
            "query_idx":       query_idx,
            "filter_col":      filter_col,
            "filter_value":    filter_value,
            "selectivity":     selectivity,
            "selectivity_pct": round(selectivity * 100, 4),
            "zone":            zone,
            "n_candidates":    len(cand_idxs),
            "query_metadata":  query_meta,
            "true_neighbors":  true_items_formatted,
            "true_sims_summary": {
                "sim_rank_1":  true_sims[0]  if true_sims else None,
                "sim_rank_k":  true_sims[-1] if true_sims else None,
                "sim_drop_1_to_k": round(true_sims[0] - true_sims[-1], 5)
                                   if len(true_sims) >= 2 else None,
                "mean_sim":    round(sum(true_sims) / len(true_sims), 5)
                               if true_sims else None,
            },
            "strategy_results": strategy_blocks,
        })

    # ── Save JSON ──────────────────────────────────────────────────────────────
    print(f"\nSaving audit JSON to {ITEM_AUDIT_JSON} ...")
    with open(ITEM_AUDIT_JSON, "w") as f:
        json.dump(audit_results, f, indent=2)
    print(f"  Saved {len(audit_results)} audit query records.")

    # ── Print + save human-readable summary ───────────────────────────────────
    lines = []
    lines.append("=" * 80)
    lines.append("ITEM-LEVEL AUDIT SUMMARY")
    lines.append("=" * 80)

    strategies_to_show = ["pre_filter", "post_filter", "bitmap",
                          "bandit_softmax", "bandit_epsilon_greedy"]

    # Overall recall per strategy
    lines.append(f"\n{'Strategy':28s}  {'Recall':7s}  {'p50 ms':8s}  "
                 f"{'Filter Violations':18s}  {'Mean sim':8s}")
    lines.append("-" * 80)

    for strat in strategies_to_show:
        recalls    = []
        latencies  = []
        violations = []
        mean_sims  = []
        for ar in audit_results:
            blk = ar["strategy_results"].get(strat, {})
            if "error" in blk or not blk:
                continue
            recalls.append(blk["recall_at_k"])
            latencies.append(blk["latency_ms"])
            violations.append(blk["n_filter_violations"])
            if blk["sim_stats"]["mean"] is not None:
                mean_sims.append(blk["sim_stats"]["mean"])
        if not recalls:
            continue
        lat_sorted = sorted(latencies)
        p50 = lat_sorted[len(lat_sorted) // 2]
        lines.append(
            f"{strat:28s}  {sum(recalls)/len(recalls):.4f}   {p50:8.2f}  "
            f"{sum(violations):>18d}  "
            f"{sum(mean_sims)/len(mean_sims):.4f}")

    lines.append("")

    # Per-query detail
    for ar in audit_results:
        lines.append("─" * 80)
        lines.append(
            f"Audit #{ar['audit_id']:02d}  zone={ar['zone']:6s}  "
            f"sel={ar['selectivity_pct']:.3f}%  "
            f"filter={ar['filter_col']}='{ar['filter_value']}'  "
            f"n_cands={ar['n_candidates']:,}")
        lines.append(
            f"  Query: {ar['query_metadata']['title'][:70]}")
        lines.append(
            f"         brand={ar['query_metadata']['brand']}  "
            f"cat={ar['query_metadata']['main_cat']}")
        ts = ar["true_sims_summary"]
        lines.append(
            f"  True neighbors: sim_rank1={ts['sim_rank_1']:.4f}  "
            f"sim_rank{K}={ts['sim_rank_k']:.4f}  "
            f"drop={ts['sim_drop_1_to_k']:.4f}  mean={ts['mean_sim']:.4f}")

        lines.append(f"  {'Strategy':28s}  {'Recall':7s}  {'ms':7s}  "
                     f"{'Violations':10s}  {'sim min':8s}  {'sim mean':8s}  "
                     f"{'Missed neighbors'}")
        for strat in strategies_to_show:
            blk = ar["strategy_results"].get(strat, {})
            if "error" in blk:
                lines.append(f"  {strat:28s}  ERROR: {blk['error']}")
                continue
            if not blk:
                continue
            arm = blk.get("arm_chosen", "─")
            missed_str = ", ".join(
                f"#{m['true_neighbor_rank']}({m['title'][:20]})"
                for m in blk["missed_true_neighbors"][:3]
            ) or "none"
            lines.append(
                f"  {strat:28s}  {blk['recall_at_k']:.4f}  "
                f"{blk['latency_ms']:7.2f}  "
                f"{blk['n_filter_violations']:>10d}  "
                f"{blk['sim_stats']['min'] or 0.0:8.4f}  "
                f"{blk['sim_stats']['mean'] or 0.0:8.4f}  "
                f"arm={arm}  missed=[{missed_str}]")
        lines.append("")

    lines.append("=" * 80)
    lines.append(f"Audit complete. {len(audit_results)} queries × "
                 f"{len(strategies_to_show)} strategies = "
                 f"{len(audit_results) * len(strategies_to_show)} result sets.")
    lines.append(f"Full item-level details: {ITEM_AUDIT_JSON}")
    lines.append("=" * 80)

    summary_text = "\n".join(lines)
    print("\n" + summary_text)

    with open(ITEM_AUDIT_TXT, "w") as f:
        f.write(summary_text)
    print(f"\nSaved summary to {ITEM_AUDIT_TXT}")
    print("Done.")


if __name__ == "__main__":
    main()
