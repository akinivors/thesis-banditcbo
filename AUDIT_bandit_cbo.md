# Bandit-CBO — Methodological Audit

**Scope:** every experiment script (`00`–`14`) and every result JSON in `results/`, cross-checked against the code that produced them. Goal: find holes, errors, and overlooked parts before this becomes a thesis claim.

**Bottom line up front.** The engineering is competent and the *headline* behavior is real: the router does send rare→pre, common→post, and never breaks the recall SLA. But the project's central scientific claim — that a *learned* contextual bandit discovers a non-trivial routing policy — is not supported by its own data. Three independent results show the learning is mostly inactive: recall is saturated (so the reward barely varies), the medium-zone "battleground" decision is set by the temperature constant rather than learned, and there is no comparison against the obvious static baseline that would likely match it. Several supporting experiments are also internally inconsistent or silently failed. None of this is fatal, but the framing and four of the experiments need to be reworked before the results are defensible.

---

## What the project gets right (so the critique is fair)

- The core trade-off is real and correctly characterized: pre-filter is exact and faster when the candidate set is tiny; post-filter is far faster at near-equal recall when the candidate set is large. Routing by selectivity is a sensible idea.
- Embeddings are genuinely L2-normalized (`02`, asserted in `04`), so "cosine = dot product" holds and the brute-force ground truth in `03` is metric-consistent with the HNSW index. No bug there.
- The realized routing is correct by zone and the SLA holds: under the bandit, recall stays ≥0.99 in every zone.
- The guardrail that forces pre-filter at sub-0.1% selectivity is well-motivated (post-filter genuinely can't meet recall there).

The problems are not in whether the system *works* — it's in whether the experiments *prove what they claim*.

---

## Critical issues

### C1 — Recall is saturated, so the "Soft-Cliff" reward is mostly inactive
`ablation_results.json` reports `recall_p10 = 1.0` in **every zone under every condition** — i.e. >90% of queries get a perfect 10/10. Mean recall sits at 0.989–0.998 everywhere except post-filter-in-rare (0.9065). The reward is `L_norm` whenever `R ≥ R_target`, so the entire `(R/R_target)^BETA` penalty only ever fires for post-filter in the rare zone.

**Why it matters:** the project is framed as a recall↔latency trade-off, but recall almost never moves. In practice the bandit is optimizing latency alone, with a thin recall guard that only matters at very low selectivity. The elaborate `BETA=10`, `R_TARGET=0.95` reward shaping is doing almost nothing.
**Fix:** state this honestly, and make recall a live variable — either tighten `K`, lower `EF_SEARCH` for the post arm so it actually risks the SLA in medium/common, or report a recall-constrained latency objective rather than a blended reward.

### C2 — The medium-zone decision is set by `TAU`, not learned
The learned Q-table (`convergence_summary.json`) shows the medium buckets are near-ties: e.g. softmax bucket `[0.031,0.036]` has `Q_pre=0.9797` vs `Q_post=0.9812` (delta **0.0015**); ε-greedy `[0.146,0.151]` delta **0.0459**. The temperature ablation then shows the routing fraction is a direct function of `TAU`, not of any learned margin:

| TAU | medium pre% | medium recall | medium p50 |
|----:|------------:|--------------:|-----------:|
| 0.01 | 88.7% | 0.9984 | 27.2 ms |
| 0.05 (chosen) | 55.1% | 0.9935 | 9.5 ms |
| 0.10 | 48.9% | 0.9902 | 5.9 ms |
| 0.50 | 47.5% | 0.9898 | 5.0 ms |

**Why it matters:** the headline "balanced ~50/50 routing in the medium zone" is an artifact of an arbitrary `TAU=0.05`, not a discovered optimum. The greedy policy (`TAU→0`) actually prefers **pre** ~89% of the time in medium. So the system's most interesting reported behavior is a temperature-tuned coin-flip over rewards that are nearly equal.
**Fix:** report the greedy/argmax policy as the "learned" policy, and present `TAU` as the explicit recall↔latency knob it actually is. Don't attribute the 50/50 split to learning.

### C3 — Reward compression explains C2 and is a real miscalibration
`L_MAX_MS=500`, but observed latencies are far smaller, so `L_norm = 1 − L/500` is squeezed into the top sliver of [0,1]. Using the exact latencies the reward sees (`selectivity_spectrum.json`):

- sel 3%: pre 9.5 ms → L_norm 0.981; post 0.86 ms → 0.998; **gap 0.017**
- sel 8%: pre 24.5 ms → 0.951; post 0.85 ms → 0.998; **gap 0.047**
- sel 15%: pre 49.1 ms → 0.902; post 2.1 ms → 0.996; **gap 0.094**

Across the whole medium zone the pre-vs-post reward gap is 0.02–0.09 — the same order as TD noise — which is exactly why the Q-deltas there are ~0.002–0.05 and the policy can't commit. In common, where pre runs 79–177 ms, the gap widens to ~0.15+ and the bandit *does* commit (Q-delta 0.28–0.36, post 100%).
**Fix:** set `L_MAX_MS` to roughly the real latency ceiling (~80–100 ms), or use `log`-latency, so the medium-zone signal is no longer below the noise floor. This is the single highest-leverage change — it directly determines whether the bandit can learn anything in the only zone where the decision is non-trivial.

### C4 — No comparison against a static selectivity threshold (the missing baseline)
A grep of the whole tree confirms there is **no static-threshold router** anywhere. The bandit's "context" is a single scalar (selectivity), so the learned policy reduces to a 1-D lookup: *pre below some selectivity, post above it.* The obvious baseline — `pre if sel < θ else post`, with θ tuned once on the oracle — is never run.

**Why it matters:** given C1–C3 (recall saturated, medium a near-tie, common decisive), a two-line static threshold would almost certainly match the bandit on recall, latency, and SLA. Without that comparison, the entire value proposition of *learning* is unquantified. This is the experiment a thesis committee will ask for first.
**Fix:** add the static-threshold router (and ideally the per-query oracle, which `13` already computes) as baselines in `06`/`14`. If the bandit doesn't beat the static rule, reframe the contribution as "online calibration of the threshold without labels" and measure *that* (e.g. regret vs the oracle threshold over time), which is a defensible and honest claim.

### C5 — The "primary visualization" (selectivity spectrum, `09`) is internally inconsistent and its crossover number is misleading
Two separate problems:

1. **Inconsistent post-filter.** `09` uses **fixed `ef=128`**; the actual system (`04`) uses **adaptive `ef = max(512, 3k/sel) ≤ 2048`**. They disagree by an order of magnitude on the same quantity: `09` reports post-filter recall of **0.066 at sel 0.5%** and **0.80 at 1%**, while the real adaptive system gets **0.9065 across the rare zone**. The headline figure therefore shows a post-filter arm that the deployed system never uses.
2. **The crossover is recall-blind.** `crossover_selectivity = 0.0028` is a *latency-only* crossover (where post first becomes faster). At that selectivity post-filter recall is ~1–7% — completely unusable. A crossover is only meaningful where post is *both* faster *and* meets the 0.95 SLA, which (even with the crippled fixed-ef) doesn't happen until ~3% selectivity (post-recall 0.952 at actual 3.16%) — roughly a 10× higher selectivity than the reported 0.28%.

**Fix:** regenerate `09` with the same adaptive-ef post-filter as `04`, and define the crossover as the selectivity where post-filter first satisfies the SLA while being faster than pre. Drop or relabel the 0.0028 figure.

### C6 — The medium zone was never actually populated; `08` failed silently
`08_selectivity_expansion.py` was written specifically to fill the 3–17% gap with composite brand×category filters, but `ground_truth_expanded.json` is `[]` — it produced nothing and nothing downstream noticed. Consequences visible in `convergence_summary.json` and `selectivity_spectrum.json`: the natural GT selectivities cluster at ~10–13 discrete spikes (≈0.35%, 0.85%, 1.35%, 2.85%, 3.35%, 7.35%, 7.85%, 14.6%, 16.9%, …) and the spectrum synthesizer can't even hit its medium targets — target 5%/10%/20% collapse to actual 3.16%/7.92%/16.9%. So every "medium zone" claim rests on ~5 selectivity spikes, not a controlled sweep.
**Fix:** debug `08` (the `meta.iloc[row_i]` row-by-row index build is the suspect) or generate medium-selectivity filters another way, then re-run `03`→`14`. Until then, the medium-zone results are under-powered.

---

## High-severity issues

### H1 — No train/test split for the routing policy
The bandit is trained and evaluated on the **same** 1,200 GT queries, cycled 10×. The reported recall/latency/routing and the Q-table are all in-sample. The convergence "epochs" measure re-exposure to a fixed query set, not generalization, and the per-epoch latency drift (e.g. ε-greedy common 10.1→6.9 ms) is partly warmup/caching, not learning. (`07_item_audit` uses 30 held-out *items*, which is far too small and is a different test.)
**Fix:** hold out a disjoint query set (or disjoint items at a given selectivity) for evaluation; report on that.

### H2 — Latency comparisons are not apples-to-apples
Pre-filter is exact brute-force kNN in NumPy/BLAS (implicitly multi-threaded); post-filter is single-threaded hnswlib C++; the bitmap arm pays a Python-callback per node and shows a `p99 = 527 ms` tail in rare that is a pybind11/GIL artifact, not a property of bitmap filtering. Any crossover derived from wall-clock p50 across these three conflates algorithm with implementation.
**Fix:** at minimum, fix threads for all arms and footnote the bitmap tail as an implementation artifact; ideally report a hardware-independent cost proxy (distance computations / nodes visited) alongside wall-clock.

### H3 — The estimator evaluation can't detect a bad estimator
`estimator_eval.json` shows medium-zone **zone-accuracy of only 0.80** and a systematic bias (rare `mean_ratio` 0.85 → underestimates by 15%), yet oracle vs estimator routing gives nearly identical recall/latency. That's presented as "the estimator is good enough," but it actually follows from C2: routing is insensitive in the medium zone because the Q-values are tied, so the comparison would look identical with a *much worse* estimator too. The eval doesn't test what it claims.
**Fix:** evaluate the estimator where routing is sensitive (after fixing C3), or report estimator error against decision flips, not against aggregate recall.

### H4 — No statistical rigor
Single runs, no confidence intervals, no seeds×repetitions, no significance tests on any latency or recall gap. Some spectrum points rest on `n=12` queries. The guardrail ablation is within noise and even points the wrong way (adding the lower guardrail that *forces* pre **lowers** measured rare-zone pre% from 97.4% to 85.8%, and slightly *reduces* rare-zone recall 0.9981→0.9972 and medium SLA 96.1%→95.8%) — i.e. the guardrail's measured effect is dominated by uncontrolled run-to-run variance.
**Fix:** ≥5 seeds per condition, report mean ± CI, and use a fixed seed across ablation arms so differences are attributable.

### H5 — "Variable-granularity / battleground" bucketing is misaligned, unstable, and (per ablation) unnecessary
- Softmax and ε-greedy ended up with **different** bucket layouts from the same data (fine grid to 12.1% vs to 20.1%), so the auto-detection is seed/data-dependent, not principled.
- The coarse softmax bucket `[0.121,0.221]` (N=2400) **straddles the 0.17 medium/common boundary**, averaging two zones with different optimal arms into one Q-value.
- Most buckets are empty (`N=0`, Q=1.0 from optimistic init); the `preferred_arm` field then reads "pre" for every unvisited bucket, which is easy to misread as "the system learned to prefer pre across the range." `fig5` hides this by plotting only `N>0` buckets.
- The N_WARMUP ablation shows warmup ∈ {200,500,2000,5000} barely changes anything (medium recall 0.9912–0.9929), so the Phase-1→Phase-2 resampling machinery — a central engineering piece — has no measurable payoff.
**Fix:** since the real selectivity distribution is ~10 discrete spikes, drop the adaptive bucketing in favor of fixed buckets that respect zone boundaries (never let one bucket cross 3% or 17%), or model selectivity continuously. Either way, justify the mechanism with an ablation that actually moves a metric, or cut it.

---

## Medium / hygiene

- **M1 — Two parallel data pipelines.** `00_build_metadata.py` (671K, the real one) and `01_prepare_data.py` (100K stratified, superseded) coexist, and `config.py` still carries unused 100K paths (`CLEAN_JSONL`, `metadata_100k.csv`) and stale "100K" docstrings in `02`. A reader can't tell which pipeline produced the data. Delete or clearly quarantine `01` and the dead config.
- **M2 — Ground truth includes `query_idx` in `candidate_idxs`.** Every consumer must remember to exclude it; `04`/`05`/`10` do, but this is a fragile design that will silently inflate recall the day a consumer forgets. Exclude it at construction time in `03`.
- **M3 — QPS is single-thread `1000/mean`** over only 100 queries, with tail-dominated means at `ef=128` (common p95 4.5 ms vs p50 1.3 ms). Report p50-based throughput and/or more queries.
- **M4 — Optimistic init Q=1.0 + tie-break-to-pre** biases empty/low-data buckets toward pre and inflates the apparent "pre-preferring" footprint; combine with H5's `N=0` issue when interpreting the Q-table.
- **M5 — Repeated-query latency caching.** Cycling identical queries 10× risks warm-cache latency drift being read as convergence (see H1); shuffle and/or interleave cold queries.

---

## Prioritized fix list

1. **Add the static-threshold (and oracle) baseline (C4)** — without it the thesis has no measured contribution. Highest priority.
2. **Recalibrate `L_MAX_MS` to ~80–100 ms (C3)** and re-run; this is what gives the bandit a learnable medium-zone signal.
3. **Make recall a live variable (C1)** so the reward's recall term actually does something, then re-evaluate.
4. **Reframe the medium-zone result around the greedy policy and present `TAU` as a knob (C2).**
5. **Regenerate the spectrum with adaptive-ef and an SLA-aware crossover (C5); fix or replace `08` to populate the medium zone (C6).**
6. **Add a held-out query split (H1) and seeds×CIs (H4).**
7. Clean up H2/H3/H5 and the M-items for a publishable methods section.

## The one-sentence reframe
As written, "a learned bandit discovers the routing policy" is not supported; what the data *does* support is "selectivity-thresholded routing meets the SLA at lower latency than any single strategy, and an online bandit can calibrate that threshold from unlabeled feedback" — but only the *first half* is currently demonstrated, and only after fixing the reward calibration will the *second half* (the actual learning claim) have a chance to show up.
