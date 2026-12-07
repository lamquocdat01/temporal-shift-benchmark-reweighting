# EXPLORATORY_PLAN_09_R2 — Addendum 01 (2026-12-06): bounds computed on whole segments

**Status: exploratory, and a deviation from `EXPLORATORY_PLAN_09_R2.md` (commit 4ad457e), made after the C1 results of that plan were seen (commit be47d7d).** The plan file itself is unchanged. Nothing here changes a registered number or verdict. No new measurement: only the stored footage records are read.

## What the plan said (C1)
- Unsupported windows are grouped into maximal runs of consecutive U windows within a segment.
- "The entry state at a run start is free."
- "Frames after a run are unconstrained."

## What was found
An independent proof check (2026-12-06) showed that the bounds of this run-local programme are valid but not always attained, because the event indicator is observed on the whole segment:

- **Entry (hold, P3).** Once an event frame is processed, the hold keeps processing until four frames after the event. The event indicator before a run therefore restricts the hold counter and the skip counter at the first frame of the run.
- **Exit (backstop, P2–P4, event recall).** An event that starts in a run and continues after it is caught for sure when its whole length is at least 16 frames, even if fewer than 16 of its frames lie in the run.

## What is done instead
- The decision sequence ranges over every sequence that the policy rule produces **on the whole segment**, from the segment start, for some score path (`bounds_dp.dp_segment`). Only counts attributed to U windows enter the objective. No entry state or completion is left free.
- Precision uses Dinkelbach's iteration over the same programme (`bounds_dp.ratio_extreme_segments`).
- The run-local programme is kept (`bounds_dp.dp_run`) and recomputed in the same run. Its bounds are stored in the columns `L_runlocal`, `U_runlocal` of `results/corrected/r2_c1_bounds.csv`; they reproduce the values of commit be47d7d exactly.
- The supported part (plug-in (A1′)), the units, the policies, the metrics and the reported summaries are those of the plan.

## Effect on the reported numbers
- Counts on the footage (`results/corrected/r2_boundary_counts.json`, `code/r2_boundary_count.py`): 79 runs of U windows; 0 start during an event or within three frames after one; 34 end inside an event that started in the run, all of whole length at least 16 frames, 2 of them with at most 15 frames in the run.
- Bounds: 15 of 450 cells change (12 of the 200 cells of P2–P7 on camera and session units). All are lower bounds of event recall of P2, P3 and P4, higher by at most 0.014. No bound is wider. Oracle violations: 0 before and after.
- Median width of event recall for P2–P4: 0.028 → 0.027. All other summary values are unchanged.

## Check added (synthetic, no real data)
`code/synthetic_r2.py` part (ii-a): every bound of the whole-segment programme is compared with the minimum and maximum over all score patterns of the whole segment, on fixed boundary configurations and on random ones (seed 20261206, stream 5). The plan's check (DP against brute force under the run-local convention) is kept as part (ii-b); it tests the implementation of the run-local programme, not attainment.
