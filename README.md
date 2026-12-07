# temporal-shift-benchmark-reweighting

Derived data, registrations and code for the paper *"Evaluation under temporal distribution shift: when benchmark reweighting identifies video frame-selection performance"* (Dat Lam Quoc, manuscript under review, 2026).

## The problem

Video recognition systems that select which frames to process (frame skipping, filtering) are evaluated on short benchmark clips but run on long continuous footage. This repository measures how the **temporal structure** of a benchmark (121 clips: CDnet 2014, LASIESTA, BMC; 166,589 frames) differs from 9.83 h of continuous multi-camera footage (MEVA, subset S8, 1,062,229 frames). It also tests, in a pre-registered design, whether benchmark metrics can be **transported** to that footage by reweighting over strata of the event history, and it reports **partial-identification bounds** on the part of the footage that the benchmark does not support.

## How to use the framework (four steps)

1. **Report the temporal structure of the benchmark**, not only its duty cycle. This means the distribution of idle-run lengths, the recency classes and the share of censored history (`code/e1_profile.py`, `code/strata.py`). Before that, check that the frame index is temporal order: numeric file order, not lexicographic (see Amendment 01).
2. **Build the strata (S, D, R, C) and compute ω**, the target frame mass in unsupported strata, on the footage profile. Do this before you trust a benchmark number for long footage (`code/bench_units.py`, `code/meva_profile.py`, `code/omega_pooling.py`). ω needs event labels or detections only; no policy has to be run.
3. **Transport only policies whose decisions follow the event history alone** (for example periodic sampling), using the transport theorem and its interval (`code/transport.py`). For policies that read an image cue, event-history strata do not remove the bias: report ω and the bounds instead. The bounds registered in `spec/` are valid but not sharp; the bounds computed on whole segments are in `code/bounds_dp.py`.
4. **Pre-register** the transported values, intervals, bounds and flip radii r\*, hashed, before you unlock the target outcomes (`code/prereg_build.py`, `code/meva_outcomes.py` refuses to run otherwise). Record any later change as a hashed amendment and report both result sets.

## Reproduce the paper's numbers from a clean clone

```
git clone https://github.com/lamquocdat01/temporal-shift-benchmark-reweighting.git && cd temporal-shift-benchmark-reweighting
pip install -r requirements.txt
python make_numbers.py
python code/synthetic_r2.py ii
```

`make_numbers.py` runs the verification (`code/e2_e5.py`: H1–H4, E2–E5) for both runs on the released profiles and regenerates the paper macros (`code/numbers_tex.py`), including the macros of the exploratory analyses, which are read from the released `results/corrected/r2_*` and `results/synthetic_r2.json`. It then compares the result key by key with `results/orig/numbers.json`, `results/corrected/numbers_corrected.json` and `paper/numbers.tex`, and prints `RESULT: 0 differences` when everything matches. No video, detector or benchmark corpus is needed.

`code/synthetic_r2.py ii` recomputes the synthetic check of the bounds (no real data; seed 20261206 set in the script) and rewrites that part of `results/synthetic_r2.json`; it prints 0 mismatches over 1,464 configurations and 14,640 comparisons. The 1,123 values of the rewritten file equal those of the committed one; on Windows the file is rewritten with CRLF line endings, so git reports it as modified although no value changed. Without the argument the script recomputes all three synthetic parts.

The registration hashes are checked against `spec/*.sha256` and `spec/PREREG_COMMITS.json`.

The upstream stages need the raw datasets, which this repository does not ship. They are: E1, cue, bench_units, the MEVA profile, policy runs on MEVA, E6, E7 and the exploratory runs on the footage (`code/r2_exploratory.py`, `code/r2_boundary_count.py`). Set the dataset locations as environment variables and run the scripts in the order listed in `code/` docstrings:
- `THS_DATASETS`: MEVA, BMC and VIRAT
- `NINE_BENCH_PROC`: the benchmark corpus tables
- `NINE_SCM_DIR`: the frame iterator and the benchmark detections
- `NINE_WEIGHTS`: `yolo26s-seg.pt`, SHA-256 `3da1d83e…837a4`

## Two runs: original and corrected (Amendment 01)

The original registration is `spec/PREREG_MEVA.json` (SHA-256 `209f2e22…`). It was committed before any policy was run on the footage.

The benchmark frame iterator ordered the non-zero-padded LASIESTA file names lexicographically. That affected all 48 LASIESTA clips, in detections, cue and frame scores alike. The error had been documented on 2026-09-27, four days before the registration, in a related study by the same author on the shared corpus. The pipeline of this paper was checked on 2026-10-03, after the outcomes of the original registration had been seen. The original registration is therefore blind to footage outcomes but not to the existence of the error. `spec/AMENDMENT_01.md` was hashed and committed before the corrected run. The corrected predictions are in `spec/PREREG_MEVA_corrected.json` (SHA-256 `a4fa70a1…`). They are not blind.

- The corrected run is the main result.
- The original run is released in full.
- The two runs give the same four verdicts (`provenance/AMENDMENT_01_RESULTS.md`).

## Exploratory analyses (not registered)

These analyses were written after every registered result had been seen. They change no registered number or verdict.

- Plan and its addendum: `spec/EXPLORATORY_PLAN_09_R2.md`, `spec/EXPLORATORY_PLAN_09_R2_ADDENDUM_01.md`. The commits that fix their order are listed in `spec/EXPLORATORY_COMMITS.json`.
- Thresholds of the added policies P6 and P7, frozen on the benchmark before the footage run: `results/corrected/r2_ops.json`.
- Code: `code/r2_exploratory.py` (added policies P5–P7, bounds for P1–P7, results by benchmark dataset), `code/bounds_dp.py` (bounds on whole segments), `code/r2_boundary_count.py`, `code/synthetic_r2.py` (synthetic checks).
- Outputs: `results/corrected/r2_exploratory.json`, `r2_c1_bounds.csv`, `r2_c2_cells.csv`, `r2_c3_cells.csv`, `r2_boundary_counts.json`, and `results/synthetic_r2.json`.
- Known limits of the code: `provenance/CODE_NOTES.md`. Some docstrings carry labels of the author's working notes ("Dot 10", "P1_FIX", "PC-1"); those notes are not part of the release.

## Layout

| path | content |
|---|---|
| `code/` | the full pipeline. Machine paths come from environment variables (`code/paths.py`). |
| `spec/` | strata specification, MEVA selection rule, detector plan and addendum, Kaggle gate registration, `PREREG_MEVA.json/.md`, `PREREG_MEVA_corrected.json/.md`, `PREREG_DECISIONS.md`, `AMENDMENT_01.md`, each with its `.sha256` where one was registered. Plus the exploratory plan and its addendum. |
| `profiles/<run>/` | per-window temporal profiles and policy metrics (`benchmark_units.parquet`, `meva_units.parquet`), strata map, `w_B`, `m_B`, ω tables, E1 census. Plus `profiles/meva_target_windows_S8.parquet` and `meva_cue_summary.csv`. |
| `results/<run>/` | operating points, E2–E7 tables, numbers files, figures; in `results/corrected/` also the exploratory outputs `r2_*`. `results/synthetic_r2.json`: synthetic checks. |
| `paper/` | `numbers.tex` (all macros of the paper). `supp_tables/`: per-cell tables moved out of the supplement (350 cells of E3 for both runs, r\*, E6 cells, E7 details). |
| `detections/` | person/object detections on the 118 MEVA S8 clips (Kaggle CUDA FP32 route), gzip. SHA-256 of the original JSON in `SHA256SUMS_json`. |
| `kaggle/` | notebook and gate package builder used for the footage detections. No weights. |
| `provenance/` | detector provenance, weights equivalence, environment, Kaggle environment and gate result, MEVA licence, LASIESTA audit, Amendment 01 results, code notes. |
| `MANIFEST.txt` | SHA-256 and size of every file |

**No benchmark or MEVA video or frame is redistributed.** Benchmark detections are not released either. They are derived from third-party benchmark videos and are shared with a companion study. To regenerate them, run `yolo26s-seg` (weights SHA-256 `3da1d83e31caec96f9300eb4064f4f62882c133c7c264d63dfe61a7c197837a4`, confidence 0.25, 640 px, CPU FP32) with the frame iterator described in `provenance/DETECTOR_PROVENANCE.md`, then check them with the 600-frame re-run gate (`code/weights_equiv.py`).

**One documented exception to path anonymisation:** `spec/MEVA_detector_plan.md` mentions a historical local storage folder. It is kept byte-identical so that its SHA-256 matches the registration.

## Licences and attribution

Code: MIT (`LICENSE-CODE`). Data: CC BY 4.0 (`LICENSE-DATA`).

"Multiview Extended Video with Activities" (MEVA) dataset by Kitware Inc. and the Intelligence Advanced Research Projects Activity (IARPA) is licensed under a Creative Commons Attribution 4.0 International License (http://creativecommons.org/licenses/by/4.0/). Only derived statistics are released here.

## Preferred citation

Dat Lam Quoc (FPT School of Business and Technology (FSB), FPT University; ORCID 0009-0004-5432-9343). *Evaluation under temporal distribution shift: when benchmark reweighting identifies video frame-selection performance.* Manuscript under review, 2026. Data and code: this repository (see `CITATION.cff`).
