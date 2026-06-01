"""
config.py — Central configuration for the Bandit-CBO experiment.

All file paths, model choices, HNSW parameters, and Bandit-CBO
hyperparameters live here. Edit this file to change any experiment setting.
"""

from pathlib import Path

# ── Paths ──────────────────────────────────────────────────────────────────
ROOT          = Path(__file__).parent
DATA_DIR      = ROOT / "data"
RESULTS_DIR   = ROOT / "results"
PLOTS_DIR     = RESULTS_DIR / "plots"

RAW_DATASET   = DATA_DIR / "meta_Electronics.json"   # <- raw file must be in data/

CLEAN_JSONL   = DATA_DIR / "products_100k.jsonl"       # unused in 671K pipeline
METADATA_CSV  = DATA_DIR / "metadata_671k.csv"
EMBEDDINGS_NPY= DATA_DIR / "electronics_vectors.npy"
GROUND_TRUTH  = DATA_DIR / "ground_truth.json"
HNSW_INDEX    = DATA_DIR / "hnsw_index.faiss"

BASELINE_RESULTS = RESULTS_DIR / "baselines_results.json"
BANDIT_RESULTS   = RESULTS_DIR / "bandit_results.json"
FULL_RESULTS     = RESULTS_DIR / "full_benchmark.json"

# ── Dataset ────────────────────────────────────────────────────────────────
SAMPLE_SIZE   = 671_750          # full corpus size (all valid records from meta_Electronics.json)
RANDOM_SEED   = 42

# Text field to embed: title + description (concatenated)
# Truncated to MAX_TEXT_CHARS to avoid extreme outliers
MAX_TEXT_CHARS = 1_000

# Metadata filter columns used in experiments
FILTER_COLUMNS = ["brand", "main_cat"]

# ── Embedding Model ────────────────────────────────────────────────────────
EMBEDDING_MODEL    = "sentence-transformers/all-mpnet-base-v2"
EMBEDDING_DIM      = 768
EMBEDDING_BATCH    = 256       # batch size during encoding
EMBEDDING_DEVICE   = "cpu"     # set to "cuda" if you have a GPU

# ── HNSW Index Parameters ──────────────────────────────────────────────────
HNSW_M          = 32           # number of bi-directional links per node
HNSW_EF_CONSTR  = 200          # ef during index construction (higher = better quality)
HNSW_EF_SEARCH  = 128          # ef during search (legacy; per-query ef now computed dynamically)
HNSW_SPACE      = "cosine"     # distance metric: "cosine" or "l2"

# ef inflation bounds for FAISS IDSelectorBitmap and post-filter searches
EF_QUALITY      = 512          # minimum efSearch to preserve graph traversal accuracy
EF_MAX          = 8192         # hard ceiling to bound worst-case latency

# Top-K neighbours to retrieve
K = 10

# ── Ground Truth Generation ────────────────────────────────────────────────
# Number of queries per selectivity zone
# Medium and common zones have very few distinct filter values (5 main_cat filters
# across both zones) so they need more queries-per-filter to reduce per-bucket
# variance and let TD learning converge properly.
GT_QUERIES_PER_ZONE = 400      # 400 rare + 400 medium + 400 common = 1200 total

# Max queries generated from a single (filter_col, filter_value) pair.
# Raised to 400 to allow medium/common zone filters (Cell Phones, Home Audio,
# Computers etc.) to contribute their full quota without being capped.
GT_MAX_QUERIES_PER_FILTER = 400

# Selectivity zone boundaries — tuned to match the Amazon Electronics distribution:
#   Rare   (<3%)  : all brand filters (0.3–1.7%) + small main_cats
#   Medium (3–17%): Cell Phones (8.4%), Home Audio (13.9%)
#   Common (>17%) : Camera & Photo (16.8%), All Electronics (16.5%), Computers (31.1%)
SELECTIVITY_RARE_MAX   = 0.03  # <3%   → rare zone
SELECTIVITY_MEDIUM_MAX = 0.17  # 3-17% → medium zone
                                # >17%  → common zone

# ── Bandit-CBO Hyperparameters ─────────────────────────────────────────────

# --- Guardrails (Stage 1) ---
# sigma_lower = K / M_MAX_NODE_VISITS
# sigma_upper = derived from bitset overhead (set empirically or use fixed value)
M_MAX_NODE_VISITS = 10_000     # max HNSW node visits before latency SLA breaks
W_MAX_MS          = 5.0        # max acceptable bitset creation time (ms)
# NOTE: sigma_lower and sigma_upper are computed in bandit_cbo.py at runtime
#       using the actual corpus size N.

# --- State Space (Stage 2) ---
N_WARMUP            = 2000     # queries before Phase 2 bucket resampling
                               # Raised from 1000: Phase 2 fired too early before,
                               # causing battleground detection with unstable Δ values.
                               # At 1200 GT queries × ~1.7 cycles ≈ 2000 queries,
                               # each bucket has ~200+ observations before resampling.
BUCKET_WIDTH_PHASE1 = 0.02     # Phase 1 uniform bucket width (2%)
BUCKET_WIDTH_BATTLE = 0.005    # Phase 2 battleground bucket width (0.5%)
BUCKET_WIDTH_EXTREME= 0.10     # Phase 2 extreme bucket width (10%)
M_MAX_BUCKETS       = 50       # maximum total bucket count
THETA_SPLIT         = 0.05     # Q-gap threshold for identifying battleground zone
N_MIN_VISITS        = 10       # min visits before a bucket is eligible for exploitation

# --- Decision Engine (Stage 3) ---
TAU                 = 0.05     # Softmax temperature (halved from 0.1 — reward scale is narrow)
EPSILON_MAX         = 0.3      # epsilon-greedy max exploration rate
EPSILON_K           = 5.0      # epsilon-greedy exponential decay constant

# --- Feedback Loop (Stage 4) ---
ALPHA_0             = 0.3      # initial TD learning rate
ALPHA_MIN           = 0.01     # minimum learning rate (non-stationarity floor)
LR_DECAY_RATE       = 0.01     # per-visit learning rate decay constant
R_TARGET            = 0.95     # recall SLA target
L_MAX_MS            = 100.0    # latency SLA ceiling (ms) — hardware p99 baseline
                               # NOTE: Must be commensurate with actual latency range (2–84 ms).
                               # At 100 ms the reward term 1−lat/100 spans 0.16–0.98, giving
                               # the optimizer a meaningful latency gradient.  At 500 ms that
                               # range collapses to 0.83–0.996, making latency nearly invisible.
BETA                = 10       # Soft Cliff SLA penalty exponent

# ── Benchmark Parameters ───────────────────────────────────────────────────
# How many queries to run during the live bandit evaluation phase
BANDIT_EVAL_QUERIES = 2_000    # total queries fed through Bandit-CBO during eval

# Selectivity values to sweep for the "selectivity spectrum" experiment
# Used to generate the crossover point discovery plot
SELECTIVITY_SWEEP = [
    0.001, 0.005, 0.01, 0.02, 0.03, 0.05,
    0.08, 0.10, 0.15, 0.20, 0.25, 0.30
]

# Post-filter efSearch values to sweep for the QPS/Recall tradeoff curve
EF_SWEEP = [16, 32, 64, 128, 256, 512]
