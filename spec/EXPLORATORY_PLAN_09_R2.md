# EXPLORATORY_PLAN_09_R2 — analyses added after the R2 review (Dot 10, written 2026-12-06)

**Status: exploratory, written after all registered results were seen.** The registered H1–H4 verdicts (all FAIL), the P1 vs P2–P4 split and the E7 mechanism analysis are known. Nothing below can change a registered number or verdict. New numbers go to `results/corrected/r2_exploratory.json` and enter the paper with prefix `Rtwo` through `paper/numbers.tex`. The paper labels every value from this plan "exploratory (after the registered results were seen)".

This file is committed **before** any new policy (P5, P6, P7) is run on the MEVA S8 footage. The new thresholds are derived on the benchmark only and frozen to `results/corrected/r2_ops.json`, which is committed before the footage run. Data: only stored records are used (corrected variant: `cache/corrected/bench_cue.parquet`, benchmark detections via `code/variant.py`, MEVA S8 frames `cache/meva_s8_frames.pkl`). No detector run, no new download, no new footage.

## C1. Bounds under the revised model (Theorem 2 of the revised paper)
- Policies: the 7 registered settings (P1 K ∈ {2, 5, 10, 30}, P2, P3, P4), the 5 metrics, and the camera, session and `all` units on all frames of the unit (the E4 scope).
- Unsupported windows (cell `U`):
  - Unsupported windows are grouped into maximal runs of consecutive U windows within a segment.
  - For P2, P3 and P4, the run contribution ranges over the admissible processing sequences. A sequence is admissible if it processes the segment-start frame, has at most 15 consecutive skipped frames, and (P3 only) processes the 4 frames after every processed event frame. The entry state at a run start is free.
  - Events and processed runs are attributed to the window of their first frame. Frames after a run are unconstrained.
  - Minimum and maximum are computed by dynamic programming. Precision uses a parametric (Dinkelbach) search over the same dynamic programme.
  - For P1, the run contribution is computed exactly from the observed event indicator (the decisions are content-independent).
- Supported windows use the plug-in (A1′):
  - Processed fraction, false opens and precision: N_S = Σ_h F_T(h) ν_B(h), Q_S = Σ_h F_T(h) δ_B(h).
  - Frame recall and event recall: N_S = Σ_h E_T(h) r_B(h), with r_B(h) = ν_B(h)/δ_B(h) the benchmark within-stratum recall. Q_S = Σ_h E_T(h) uses the **observed** target event frames (or event onsets).
- Reported:
  - plug-in and oracle bounds per cell;
  - median width per policy × metric (camera and session units);
  - share of cells whose plug-in bounds contain the observed full-unit value, per policy and overall;
  - the oracle containment, as an implementation check only (it holds by construction).
- The registered E4 table stays as registered.

## C2. Two (three) added policies, to separate "stateful" from "cue-driven"
All policies process the first frame of every segment and restart at segment starts (registered convention).
- **P5, event-driven, cue-blind, stateful.**
  - Rule: process every K-th frame with K = 10. After a processed frame with g_t = 1, also process the next H = 15 frames; any processed event frame inside this hold restarts it. The periodic count restarts after every processed frame.
  - Averaged over the 10 initial offsets of the periodic count, like P1.
  - The decisions depend only on the event indicator at processed frames, never on the image cue.
  - K = 10 and H = 15 are fixed here and not tuned.
- **P6, stateless raw-cue threshold.**
  - Rule: process frame t if mad_t > τ6, with mad the raw frame-difference cue. No normaliser, no backstop, no hold.
- **P7, normalised-cue threshold without backstop.**
  - Rule: process frame t if d̃_t > τ7, with the registered causal median normaliser (1,800 frames). No backstop, no hold.
  - P7 isolates the normaliser state from the backstop or hold state.
- **Threshold rule (fixed before the footage run).**
  - τ6 and τ7 are the largest values with pooled benchmark event recall (b′) ≥ 0.90. This is the registered rule for τ2–τ4: `bench_units.search_tau`, log grid of 60 points on [1e-3, 1e2], then 25 bisection steps.
  - Computed on the 121 corrected benchmark clips, frozen to `results/corrected/r2_ops.json`, committed before the footage run.
- **Evaluation: the registered H3 machinery, unchanged.**
  - Camera and session units, transportable frames, pooling-dependent block excluded.
  - Naive = pooled benchmark value. Transport = registered post-stratified estimator.
  - A cell meets the criterion if |e_transport| ≤ 0.5 |e_naive|. Cells with an undefined observed or transported value, or with e_naive = 0, are excluded.
  - Reported per policy: number of cells, rate, median error ratio, median |e_naive|, and the `all`-unit naive, transport and observed values per metric.
- **Expected pattern, written before the run.**
  - If the failure of P2–P4 is driven by the cue: P6 and P7 show low rates (like P2–P4) and P5 shows a high rate (like P1).
  - If it is driven by the policy's state as such: P5 is low and P6 high.
  - Any other pattern is reported as it comes. No success threshold is set.

## C3. Per benchmark dataset
- Benchmark side: CDnet 2014 (53), LASIESTA (48), BMC (20) separately.
- Same registered cell map (rule v2). A cell without windows in the dataset is treated as unsupported for that dataset.
- Same H3 denominator cells as registered (`role == H3_denominator`).
- Naive and transport are recomputed with the dataset's videos only; observed values are unchanged.
- Reported per dataset:
  - rate and median error ratio for P1 (K ∈ {2, 5, 10, 30}) and for P2–P4;
  - TV(w_B^dataset, w_T) under (b′);
  - share of benchmark frames in the unknown-recency label.
- Census by construction (A5): the share of benchmark frames lying at least 1,800 frames after their clip start, the only frames that could in principle reach recency ≥ 1,800; and the number of clips with at least 1,801 frames.

## Synthetic checks (B3; no real data)
- Seed 20261206; ≥ 1,000 replications for every coverage statement.
- (i) Coverage of the video-bootstrap percentile interval for M(ŵ_T, B) (Theorem 1(a) as stated), on a finite population of simulated benchmark clips.
- (ii) Bounds attainment: the dynamic-programming bounds equal brute-force enumeration on short runs, and the optimising sequences are reproduced by the actual policy code fed with a constructed score.
- (iii) Counterexample of Proposition 4: identical event process in source and target, different score law. The transport bias is compared with the closed form, for every event-history stratification tried.

## Not done
- No p-values or multiplicity adjustment for any analysis in this plan.
- No new hypothesis is registered.
