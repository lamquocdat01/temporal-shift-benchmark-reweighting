# Notes on known limits of the code

These notes record known limits of the code. None of them changes a number of the paper; no registered file was edited.

## `code/bounds_dp.py` (exploratory; Theorem 3 of the paper)

- `ratio_extreme_segments` returns `nan` when the supported denominator is zero (`b = 0`) and the optimiser of the
  current iterate has no processed frame in the unsupported windows. This is outside the assumption
  `Q_S + P_U > 0` of Theorem 3; the ratio may still be defined on other decision sequences. On the footage `b > 0`
  in every cell, so no reported bound is affected.
- The Dinkelbach loop stops at an absolute tolerance of `1e-12` or after `max_iter = 100` iterations; in the second
  case it returns the current iterate without a warning.

## `code/flip_radius.py` (registered code, left byte-identical)

- `r_star_ratio_general` ends with an assertion at tolerance `1e-7`. This is tighter than the feasibility tolerance of
  the LP solver: on random three-stratum problems the assertion can stop the call although the result is correct to
  about `2e-7`. If the code is changed later, `1e-6` is a safer tolerance. The registered run completed without it.
- `r_star_linear` returns `inf` when the smallest difference over the allowed strata is exactly `0` and every other
  difference is non-negative. Under Proposition 3 of the paper a tie counts as a flip, so the radius is finite there
  (all mass moved to the strata with difference `0`). The two readings differ only at an exact tie.
- The module docstring uses the numbering that was in force when the code was registered: "Proposition 2" there is
  Proposition 3 (flip radius) of the paper, and "Theorem 1b" is the registered bound discussed after Theorem 3.
- For the two recalls the registration calls `r_star_ratio_shared_den` with the difference of the per-frame numerators,
  `nu_1 - nu_2`, as stated in the section of the paper on the flip radius; the function raises an error if the
  minimising profile has a zero denominator.

## `code/synthetic_r2.py` (exploratory)

- The fixed case named "PC-2" has six idle frames in front of the unsupported run, so that every window has six
  frames. A second layout of the same configuration (four idle frames, windows of two frames, unsupported windows 2
  to 4) is not in the set of fixed cases; adding it would change the counts printed in the paper. It was checked
  separately: the number of caught events is `[1, 1]` by exhaustive search and `[1, 1]` by the whole-segment programme.
