"""
05_bandit_cbo.py — Core Bandit-CBO system.

Contains:
    SelectivityEstimator  — reservoir-sampling based filter selectivity estimation
    QTable                — discretized Q-table with variable-granularity buckets
    BanditCBO             — the full optimizer: guardrails + decision engine + feedback
    BanditCBORunner       — wraps BanditCBO around actual HNSW search execution

Run standalone to evaluate on ground truth:
    python 05_bandit_cbo.py

Output files:
    results/bandit_results.json
"""

import json
import time
import math
import threading
import numpy as np
import hnswlib
from pathlib import Path
from typing import Literal
from tqdm import tqdm
from collections import defaultdict

from config import (
    EMBEDDINGS_NPY, METADATA_CSV, GROUND_TRUTH,
    HNSW_INDEX, BANDIT_RESULTS, RESULTS_DIR, DATA_DIR,
    K, EMBEDDING_DIM, HNSW_SPACE, HNSW_EF_SEARCH,
    # Bandit-CBO hyperparameters
    M_MAX_NODE_VISITS, W_MAX_MS,
    N_WARMUP, BUCKET_WIDTH_PHASE1, BUCKET_WIDTH_BATTLE,
    BUCKET_WIDTH_EXTREME, M_MAX_BUCKETS, THETA_SPLIT, N_MIN_VISITS,
    TAU, EPSILON_MAX, EPSILON_K,
    ALPHA_0, ALPHA_MIN, LR_DECAY_RATE,
    R_TARGET, L_MAX_MS, BETA,
)
import importlib
_baselines = importlib.import_module("04_baselines")
build_hnsw_index = _baselines.build_hnsw_index
post_filter      = _baselines.post_filter
pre_filter       = _baselines.pre_filter
bitmap_filter    = _baselines.bitmap_filter
recall_at_k      = _baselines.recall_at_k

import pandas as pd

RESULTS_DIR.mkdir(parents=True, exist_ok=True)

# ─────────────────────────────────────────────────────────────────────────────
# 1. SelectivityEstimator
# ─────────────────────────────────────────────────────────────────────────────

class SelectivityEstimator:
    """
    Estimates filter selectivity via reservoir sampling.

    Instead of scanning the full corpus for every query, we maintain a
    random reservoir of RESERVOIR_SIZE indices. The fraction of reservoir
    items matching the filter gives an O(1) selectivity estimate.

    Accuracy improves with reservoir size (default 2000 gives <5% error
    for selectivities above 1%).
    """

    RESERVOIR_SIZE = 2_000

    def __init__(self, N: int, seed: int = 42):
        rng = np.random.default_rng(seed)
        self.reservoir = rng.integers(0, N, size=self.RESERVOIR_SIZE)

    def estimate(self, candidate_set: set[int]) -> float:
        """
        Returns estimated selectivity in [0, 1].
        candidate_set: set of global indices that pass the filter.
        """
        hits = sum(1 for idx in self.reservoir if idx in candidate_set)
        return hits / self.RESERVOIR_SIZE


# ─────────────────────────────────────────────────────────────────────────────
# 2. QTable
# ─────────────────────────────────────────────────────────────────────────────

class QTable:
    """
    Discretized Q-table with variable-granularity buckets.

    Each bucket covers a selectivity range and tracks:
        Q[bucket_id][arm]  — expected reward for arm in { 'pre', 'post' }
        N[bucket_id]       — visit count

    Phase 1 (t < N_WARMUP): uniform 2% buckets.
    Phase 2 (t >= N_WARMUP): adaptive resampling concentrates tight buckets
                              around the battleground (crossover) zone.
    """

    ARMS = ("pre", "post")

    def __init__(self, sigma_lower: float, sigma_upper: float):
        self.sigma_lower = sigma_lower
        self.sigma_upper = sigma_upper
        self.phase       = 1
        self._lock       = threading.Lock()

        self._build_uniform_buckets()

    # ── bucket construction ───────────────────────────────────────────────

    def _build_uniform_buckets(self):
        """Phase 1: uniform buckets of width BUCKET_WIDTH_PHASE1."""
        lo = self.sigma_lower
        hi = self.sigma_upper
        width = BUCKET_WIDTH_PHASE1

        boundaries = []
        cur = lo
        while cur < hi - 1e-9:
            nxt = min(cur + width, hi)
            boundaries.append((cur, nxt))
            cur = nxt

        self._init_from_boundaries(boundaries)

    def _init_from_boundaries(self, boundaries: list[tuple[float, float]]):
        self.buckets = boundaries                          # [(lo, hi), ...]
        self.Q = {
            i: {"pre": 1.0, "post": 1.0}                  # optimistic init
            for i in range(len(boundaries))
        }
        self.N = {i: 0 for i in range(len(boundaries))}

    # ── public API ────────────────────────────────────────────────────────

    def bucket_id(self, selectivity: float) -> int:
        """Map a selectivity value to its bucket index."""
        s = max(self.sigma_lower, min(selectivity, self.sigma_upper - 1e-9))
        for i, (lo, hi) in enumerate(self.buckets):
            if lo <= s < hi:
                return i
        return len(self.buckets) - 1          # clamp to last bucket

    def get_q(self, bucket_id: int) -> dict:
        """Return {arm: Q_value} for the given bucket."""
        with self._lock:
            return dict(self.Q[bucket_id])

    def get_visits(self, bucket_id: int) -> int:
        with self._lock:
            return self.N[bucket_id]

    def update(self, bucket_id: int, arm: str, reward: float,
               alpha: float | None = None) -> None:
        """
        Temporal Difference update (called from background thread):
            Q_new = Q_old + alpha * (reward - Q_old)
        """
        with self._lock:
            self.N[bucket_id] += 1
            n = self.N[bucket_id]
            if alpha is None:
                alpha = max(ALPHA_MIN, ALPHA_0 / (1 + LR_DECAY_RATE * n))
            self.Q[bucket_id][arm] += alpha * (reward - self.Q[bucket_id][arm])

    def resample_buckets(self) -> None:
        """
        Phase 2 bucket resampling: concentrate resolution around the
        battleground (selectivity range where Q-values are closest).

        Called once after N_WARMUP queries have been processed.
        """
        with self._lock:
            self.phase = 2

            # Find the battleground: buckets where |Qpre - Qpost| < theta_split
            # Only consider buckets with actual observations (N>0) to avoid
            # empty buckets with optimistic init Q=1.0 polluting the detection.
            battleground_mid = []
            for i, (lo, hi) in enumerate(self.buckets):
                q = self.Q[i]
                if self.N[i] > 0 and abs(q["pre"] - q["post"]) < THETA_SPLIT:
                    battleground_mid.append((lo + hi) / 2)

            if not battleground_mid:
                # No battleground found yet — keep phase 1 buckets
                return

            bg_lo = max(self.sigma_lower, min(battleground_mid) - 0.05)
            bg_hi = min(self.sigma_upper, max(battleground_mid) + 0.05)

            # Build new bucket list
            # Bug that was here: when bg_lo > sigma_lower, the first EXTREME
            # bucket could overshoot bg_lo and consume part of the intended
            # battleground zone.  Example: bg_lo=0.121, first extreme bucket
            # advances cur from 0.001 to 0.101, second from 0.101 to 0.201 —
            # overshooting bg_lo=0.121 and leaving only the tail (0.201–0.221)
            # for fine buckets where no queries actually exist.
            # Fix: snap EXTREME bucket width to bg_lo (or bg_hi) when it would
            # overshoot the battleground boundary.
            new_boundaries = []
            cur = self.sigma_lower
            while cur < self.sigma_upper - 1e-9:
                if bg_lo <= cur < bg_hi:
                    width = BUCKET_WIDTH_BATTLE
                else:
                    width = BUCKET_WIDTH_EXTREME
                    # Snap to battleground boundary to avoid overshoot
                    if cur < bg_lo and cur + width > bg_lo:
                        width = bg_lo - cur
                    elif cur >= bg_hi and cur + width > self.sigma_upper:
                        width = self.sigma_upper - cur
                nxt = min(cur + width, self.sigma_upper)
                if nxt <= cur:      # safety guard against zero-width buckets
                    break
                new_boundaries.append((cur, nxt))
                cur = nxt
                if len(new_boundaries) >= M_MAX_BUCKETS:
                    # Close off remaining range into one large bucket
                    if cur < self.sigma_upper:
                        new_boundaries.append((cur, self.sigma_upper))
                    break

            # Carry over Q-values: map each old bucket's mid-point to the new
            # bucket it falls in, then weight-average the learned values.
            #
            # Bug that was here: new buckets init at Q=1.0 (optimistic).
            # The old code averaged each old Q with that 1.0:
            #   Q[new] = (1.0 + old_Q) / 2
            # This pulled every carried-over value ~halfway back to 1.0,
            # systematically erasing what Phase 1 learned and forcing
            # Phase 2 to re-learn from scratch.
            #
            # Fix: accumulate old Q-values per new bucket, then assign the
            # weighted average. Only observed buckets (N>0) contribute;
            # new buckets with no old mapping keep the optimistic 1.0 init
            # (correct — we genuinely know nothing about those ranges yet).
            old_Q       = self.Q
            old_N       = self.N
            old_buckets = self.buckets
            self._init_from_boundaries(new_boundaries)   # Q reset to 1.0, N reset to 0

            accum = {i: {"pre": 0.0, "post": 0.0, "q_count": 0, "n_sum": 0}
                     for i in range(len(new_boundaries))}

            for old_i, (lo, hi) in enumerate(old_buckets):
                if old_N[old_i] == 0:
                    continue   # unobserved — don't pollute new buckets with 1.0
                mid   = (lo + hi) / 2
                new_i = self.bucket_id(mid)
                for arm in self.ARMS:
                    accum[new_i][arm] += old_Q[old_i][arm]
                accum[new_i]["q_count"] += 1        # number of old buckets merged
                accum[new_i]["n_sum"]   += old_N[old_i]  # total visit count carried over

            for new_i, acc in accum.items():
                if acc["q_count"] > 0:
                    for arm in self.ARMS:
                        self.Q[new_i][arm] = acc[arm] / acc["q_count"]
                    # Carry over actual visit counts so:
                    # (a) N_MIN_VISITS exploration doesn't restart for learned buckets
                    # (b) alpha decay continues from the correct n, preventing
                    #     high-alpha instability in early Phase 2 updates.
                    # Bug that was here: used q_count (always 1 for 1-to-1 mappings)
                    # instead of n_sum, which reset every bucket to N=1 after
                    # Phase 2 and caused alpha≈0.3 on first post-Phase 2 updates.
                    self.N[new_i] = acc["n_sum"]

    def summary(self) -> str:
        with self._lock:
            lines = [f"QTable (phase {self.phase}, {len(self.buckets)} buckets)"]
            for i, (lo, hi) in enumerate(self.buckets):
                q = self.Q[i]
                lines.append(
                    f"  [{lo:.3f}, {hi:.3f})  N={self.N[i]:4d}  "
                    f"pre={q['pre']:.3f}  post={q['post']:.3f}  "
                    f"Δ={abs(q['pre']-q['post']):.3f}"
                )
            return "\n".join(lines)


# ─────────────────────────────────────────────────────────────────────────────
# 3. BanditCBO
# ─────────────────────────────────────────────────────────────────────────────

Arm = Literal["pre", "post"]

class BanditCBO:
    """
    The Bandit-CBO optimizer.

    Given an estimated selectivity, decides whether to route to
    Pre-filter or Post-filter using a Softmax decision policy, bounded
    by deterministic guardrails at the extremes.

    Usage:
        cbo = BanditCBO(N=100_000)
        arm = cbo.choose_arm(selectivity=0.07)
        # ... execute the chosen arm and measure latency L, recall R ...
        cbo.observe(selectivity=0.07, arm=arm, latency_ms=L, recall=R)
    """

    def __init__(self, N: int, mode: Literal["softmax", "epsilon_greedy"] = "softmax"):
        self.N    = N
        self.mode = mode

        # ── Guardrail thresholds (derived from spec formulas) ─────────────
        # sigma_lower = K / M_MAX_NODE_VISITS
        self.sigma_lower = K / M_MAX_NODE_VISITS

        # sigma_upper = W_MAX_MS / (N * c_bit) where c_bit is calibrated at 1e-6 ms/item
        # We use a conservative default; override via calibrate() if needed.
        c_bit = 1e-6          # ms per item for bitset construction (conservative estimate)
        self.sigma_upper = W_MAX_MS / (N * c_bit)
        self.sigma_upper = min(self.sigma_upper, 0.95)   # safety clamp

        self.qtable   = QTable(self.sigma_lower, self.sigma_upper)
        self.estimator= None   # injected via set_estimator()

        self._query_count = 0

    def set_estimator(self, estimator: SelectivityEstimator) -> None:
        self.estimator = estimator

    def calibrate_sigma_upper(self, sigma_upper: float) -> None:
        """Override sigma_upper if you have empirical bitset timing data."""
        self.sigma_upper = sigma_upper
        self.qtable.sigma_upper = sigma_upper

    # ── Core API ──────────────────────────────────────────────────────────

    def choose_arm(self, selectivity: float) -> tuple[Arm, int]:
        """
        Stage 1 (Guardrails) + Stage 3 (Decision Engine).

        Returns (arm, bucket_id).
            arm: "pre" or "post"
            bucket_id: the Q-table bucket for this selectivity (needed for observe())
        """
        # ── Guardrails ────────────────────────────────────────────────────
        if selectivity < self.sigma_lower:
            # HNSW would degrade → force Pre-filter
            return "pre", -1

        if selectivity > self.sigma_upper:
            # Bitset overhead dominates → force Post-filter
            return "post", -2

        # ── Bandit zone ───────────────────────────────────────────────────
        bucket_id = self.qtable.bucket_id(selectivity)
        n_visits  = self.qtable.get_visits(bucket_id)

        # Minimum visit threshold: random exploration until N_MIN_VISITS
        if n_visits < N_MIN_VISITS:
            arm = "pre" if np.random.random() < 0.5 else "post"
            return arm, bucket_id

        q = self.qtable.get_q(bucket_id)

        if self.mode == "softmax":
            arm = self._softmax_choice(q)
        else:
            arm = self._epsilon_greedy_choice(q)

        return arm, bucket_id

    def observe(
        self,
        selectivity: float,
        arm: Arm,
        latency_ms: float,
        recall: float,
        bucket_id: int,
    ) -> float:
        """
        Stage 4 (Feedback Loop).
        Compute reward and update the Q-table synchronously.

        Threading note: the original design used background threads for updates,
        but this created a race condition where in-flight update threads could
        write to stale bucket_ids after Phase 2 resampling reshuffled self.Q.
        The cost of a synchronous update is ~microseconds (dict lookup + float
        arithmetic), so the threading gain was illusory and the race condition
        was a real correctness risk. Removed.
        """
        reward = self._soft_cliff_reward(latency_ms, recall)

        # Guardrail queries (bucket_id < 0) don't update the bandit state
        if bucket_id >= 0:
            self.qtable.update(bucket_id, arm, reward)

        self._query_count += 1

        # Phase 2 resampling trigger — fires synchronously, after the current
        # update has already been applied with the correct Phase 1 bucket_id.
        if self._query_count == N_WARMUP:
            self.qtable.resample_buckets()

        return reward

    # ── Internal decision mechanisms ──────────────────────────────────────

    def _softmax_choice(self, q: dict) -> Arm:
        """
        Boltzmann (Softmax) selection:
            P(pre) = exp(Q_pre / tau) / (exp(Q_pre / tau) + exp(Q_post / tau))
        """
        q_pre  = q["pre"]
        q_post = q["post"]
        # Numerically stable softmax
        max_q  = max(q_pre, q_post)
        e_pre  = math.exp((q_pre  - max_q) / TAU)
        e_post = math.exp((q_post - max_q) / TAU)
        p_pre  = e_pre / (e_pre + e_post)
        return "pre" if np.random.random() < p_pre else "post"

    def _epsilon_greedy_choice(self, q: dict) -> Arm:
        """
        Exponential Decay ε-greedy:
            Δ = |Q_pre - Q_post|
            ε = ε_max * exp(-k * Δ)
        """
        delta   = abs(q["pre"] - q["post"])
        epsilon = EPSILON_MAX * math.exp(-EPSILON_K * delta)
        if np.random.random() < epsilon:
            return "pre" if np.random.random() < 0.5 else "post"
        return "pre" if q["pre"] >= q["post"] else "post"

    def _soft_cliff_reward(self, latency_ms: float, recall: float) -> float:
        """
        Soft Cliff SLA reward function:
            L_norm = max(0, 1 - L / L_max)
            if R >= R_target: reward = L_norm
            else:             reward = L_norm * (R / R_target)^beta
        """
        l_norm = max(0.0, 1.0 - latency_ms / L_MAX_MS)
        if recall >= R_TARGET:
            return l_norm
        else:
            return l_norm * (recall / R_TARGET) ** BETA

    @property
    def query_count(self) -> int:
        return self._query_count

    def print_state(self) -> None:
        print(f"\nBandit-CBO state after {self._query_count} queries:")
        print(f"  sigma_lower = {self.sigma_lower:.4f}  "
              f"sigma_upper = {self.sigma_upper:.4f}")
        print(self.qtable.summary())


# ─────────────────────────────────────────────────────────────────────────────
# 4. BanditCBORunner
# ─────────────────────────────────────────────────────────────────────────────

class BanditCBORunner:
    """
    Ties together BanditCBO with the actual HNSW index and embeddings.

    Usage:
        runner = BanditCBORunner(embeddings, index, N=100_000, mode="softmax")
        result = runner.query(query_vec, candidate_idxs, k=10)
    """

    def __init__(
        self,
        embeddings: np.ndarray,
        index: hnswlib.Index,
        N: int,
        mode: Literal["softmax", "epsilon_greedy"] = "softmax",
    ):
        self.embeddings = embeddings
        self.index      = index
        self.bandit     = BanditCBO(N=N, mode=mode)
        self.estimator  = SelectivityEstimator(N=N)
        self.bandit.set_estimator(self.estimator)

    def query(
        self,
        query_vec: np.ndarray,
        candidate_idxs: np.ndarray,
        k: int = K,
        true_selectivity: float | None = None,
    ) -> dict:
        """
        Execute a single hybrid query through Bandit-CBO.

        query_vec:         (D,) float32 L2-normalised query embedding
        candidate_idxs:    numpy array of global indices passing the filter
        k:                 number of neighbours to return
        true_selectivity:  if provided, skip estimation and use this directly
                           (useful during benchmarking for exact zone control)

        Returns dict with keys:
            arm, selectivity, latency_ms, retrieved (list[int])
        """
        candidate_set = set(candidate_idxs.tolist())

        # Selectivity estimation
        if true_selectivity is not None:
            selectivity = true_selectivity
        else:
            selectivity = self.estimator.estimate(candidate_set)

        # Decision
        arm, bucket_id = self.bandit.choose_arm(selectivity)

        # Execution
        if arm == "pre":
            retrieved, latency = pre_filter(
                self.embeddings, query_vec, candidate_idxs, k)
        else:
            retrieved, latency = post_filter(
                self.index, query_vec, candidate_set, k, HNSW_EF_SEARCH)

        return {
            "arm":         arm,
            "bucket_id":   bucket_id,
            "selectivity": selectivity,
            "latency_ms":  latency,
            "retrieved":   retrieved,
        }

    def observe(self, result: dict, recall: float) -> float:
        """Feed the observed recall back into the bandit for learning."""
        return self.bandit.observe(
            selectivity = result["selectivity"],
            arm         = result["arm"],
            latency_ms  = result["latency_ms"],
            recall      = recall,
            bucket_id   = result["bucket_id"],
        )


# ─────────────────────────────────────────────────────────────────────────────
# 5. Standalone evaluation
# ─────────────────────────────────────────────────────────────────────────────

def run_bandit_eval(
    runner: BanditCBORunner,
    gt_queries: list[dict],
    embeddings: np.ndarray,
    k: int,
    n_cycles: int = 5,
    use_true_selectivity: bool = True,
) -> list[dict]:
    """
    Run Bandit-CBO over the ground truth query set (repeated n_cycles times).
    The bandit learns across cycles, so later cycles should show better routing.

    use_true_selectivity=True  (default / main benchmark):
        Uses the exact pre-computed selectivity for each query.
        Tests the bandit algorithm assuming perfect selectivity information.
        This is the controlled evaluation that isolates routing policy quality.

    use_true_selectivity=False (estimator evaluation):
        Uses the reservoir-based SelectivityEstimator to estimate selectivity
        at query time, exactly as the system would operate in production.
        Measures the degradation from estimation noise.
    """
    all_results = []
    strategy_suffix = "" if use_true_selectivity else "_est"

    # Shuffle query order to avoid zone-ordering artefacts
    import random as _random
    shuffled = list(gt_queries) * n_cycles
    _random.shuffle(shuffled)

    for qt in tqdm(shuffled, desc=f"  bandit_{runner.bandit.mode}{strategy_suffix}"):
        query_vec = embeddings[qt["query_idx"]].copy()
        # Exclude query item from its own candidate set — same fix as 04_baselines.py
        # Without this, pre_filter finds the query itself (sim=1.0) as the #1 result,
        # displacing one true neighbor and permanently capping recall at (K-1)/K = 0.9
        cand_idxs = np.array([i for i in qt["candidate_idxs"] if i != qt["query_idx"]])

        result = runner.query(
            query_vec,
            cand_idxs,
            k=k,
            true_selectivity=qt["selectivity"] if use_true_selectivity else None,
        )

        rec = recall_at_k(result["retrieved"], qt["true_neighbors"], k)
        runner.observe(result, rec)

        all_results.append({
            "query_id":         qt["query_id"],
            "strategy":         f"bandit_{runner.bandit.mode}{strategy_suffix}",
            "filter_col":       qt["filter_col"],
            "filter_value":     qt["filter_value"],
            "selectivity":      qt["selectivity"],
            "estimated_sel":    result["selectivity"],   # may differ when estimator is used
            "zone":             qt["zone"],
            "latency_ms":       round(result["latency_ms"], 4),
            "recall":           round(rec, 4),
            "arm_chosen":       result["arm"],
            "n_results":        len(result["retrieved"]),
            "query_count":      runner.bandit.query_count,
            "sel_exact":        use_true_selectivity,
        })

    return all_results


def main():
    print("Loading embeddings ...")
    embeddings = np.load(EMBEDDINGS_NPY).astype(np.float32)
    N = len(embeddings)
    _baselines.validate_embeddings(embeddings)

    print("Loading ground truth ...")
    with open(GROUND_TRUTH) as f:
        gt_queries = json.load(f)
    print(f"  {len(gt_queries)} queries")

    print("Loading HNSW index ...")
    index = build_hnsw_index(embeddings, HNSW_INDEX)

    all_results = []

    for mode in ["softmax", "epsilon_greedy"]:
        # ── Main benchmark: perfect selectivity (controlled evaluation) ────
        print(f"\nRunning Bandit-CBO ({mode}) [true selectivity] ...")
        runner = BanditCBORunner(embeddings, index, N=N, mode=mode)
        results = run_bandit_eval(runner, gt_queries, embeddings, K,
                                  n_cycles=10, use_true_selectivity=True)
        all_results.extend(results)
        runner.bandit.print_state()

        # ── Estimator evaluation: reservoir-based selectivity ─────────────
        # A FRESH runner so the Q-table starts from scratch — same conditions
        # as the main benchmark. This isolates the effect of estimation noise.
        print(f"\nRunning Bandit-CBO ({mode}) [reservoir estimator] ...")
        runner_est = BanditCBORunner(embeddings, index, N=N, mode=mode)
        results_est = run_bandit_eval(runner_est, gt_queries, embeddings, K,
                                      n_cycles=10, use_true_selectivity=False)
        all_results.extend(results_est)
        print(f"  Estimator run complete. Q-table not printed (see main run above).")

    print(f"\nSaving {len(all_results)} results to {BANDIT_RESULTS} ...")
    with open(BANDIT_RESULTS, "w") as f:
        json.dump(all_results, f, indent=2)
    print("Done.")


if __name__ == "__main__":
    main()
