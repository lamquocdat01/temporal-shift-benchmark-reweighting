"""B3 (Dot 10): synthetic checks of the revised theory. Seed 20261206. No real data.

  (i)   Theorem 1 (transport) as stated: coverage of the benchmark-video bootstrap percentile interval for the
        conditional estimand M(w_hat_T, B), with the population = a finite pool of simulated clips
        (A0 holds exactly: clips are drawn i.i.d. from the pool's empirical law). R >= 1000 replications.
  (ii)  Theorem 3 (bounds). Two checks:
        (ii-a) whole-segment exhaustive check (P1_FIX round 1): for scaled-down backstop / hold constants and for
               the registered constants on short segments, the bounds of bounds_dp.dp_segment (and the Dinkelbach
               ratio) equal the minimum / maximum over EVERY exceedance pattern of the whole segment run through
               the rule; counts are taken by a routine written from policies.window_metrics, which is itself
               cross-checked against policies.window_metrics. Includes the counterexamples PC-1 and PC-2 of the
               proof check, fixed boundary configurations and >= 1000 random configurations. On long segments
               the optimisers are replayed through the registered code policies._thresh and, as cue paths with
               values in {0, 255}, through cue.normalise and policies.p2 / p3 (P6, P7: r2_exploratory.p6 / p7)
               with the registered thresholds (read from results/corrected; no footage or benchmark data is
               read); the closed forms for P2 / P4 and for the rules without backstop are compared.
        (ii-b) implementation check of the legacy run-local programme bounds_dp.dp_run (Dot 10): DP vs brute
               force under the SAME free-entry / free-completion convention. It checks the code of that
               relaxation, not sharpness; (ii-a) also tabulates where the relaxation is not attained.
  (iii) Proposition 2 (impossibility): identical event process and segment-length law in source and target,
        different cue law given the event indicator. Transport bias for memoryless thresholds vs the closed
        form, for three event-history stratifications of increasing fineness; backstop policy in the idle
        regime vs rho_k(q); the registered P2 rule (normalised cue + backstop); cue-blind P1 and P5 (bias ~ 0).
        Two target cue laws: 'shape' (different noise / contrast) and 'scale' (target cue = 3 x source cue).
Output: results/synthetic_r2.json
Usage: python code/synthetic_r2.py [R_cov] [R_cex]       (defaults 1000 1000)
       python code/synthetic_r2.py ii                    recompute part (ii) only and update the JSON in place
"""
from __future__ import annotations
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import integrate, stats

sys.path.insert(0, str(Path(__file__).resolve().parent))
import strata as ST                                   # noqa: E402
import synthetic_check as SC                          # noqa: E402
from policies import _thresh, window_metrics          # noqa: E402
from bounds_dp import (dp_run, simulate_rule, objective_value, is_admissible, dp_segment, brute_segment,  # noqa: E402
                       u_counts, ratio_extreme_segments, u_runs, run_extreme, ratio_extreme)

SEED = 20261206
REPO = Path(__file__).resolve().parents[1]
OUT = REPO / "results" / "synthetic_r2.json"
WIN = 300
MC = ["n", "P", "TP", "E", "ev", "caught", "fo"]
NUMDEN = {"proc": ("P", "n"), "frec": ("TP", "E"), "erec": ("caught", "ev"), "fo": ("fo", "n"), "prec": ("TP", "P")}


def wm(p, g):
    return window_metrics(p, g)                       # n, P, TP, E, n_ev, ev_caught, n_fo


# ================================================================== (i) coverage of Theorem 1 (transport)
def clip_table(rng, g, tau, uid):
    dn = SC.cue(rng, g)
    wt = ST.window_table(g)
    _, pol = SC.window_sums(g, dn, tau)
    d = dict(key=wt.key.values, uid=np.full(len(wt), uid), n=wt.n.values.astype(float),
             E=np.bincount(np.arange(len(g)) // WIN, weights=g, minlength=len(wt)))
    for pn in ("P1", "P2"):
        for k in ("P", "TP", "caught", "fo"):
            d[f"{pn}_{k}"] = pol[pn][k]
    s, _, _ = ST.events(g)
    d["ev"] = np.bincount(s // WIN, minlength=len(wt)).astype(float)
    return pd.DataFrame(d)


def coverage(rng, R, B=999, n_pool=3000, V=121):
    t0 = time.time()
    tau = 3.0                                          # fixed threshold on the normalised synthetic cue
    L = np.exp(rng.uniform(np.log(250), np.log(3000), n_pool)).astype(int)
    pool = pd.concat([clip_table(rng, SC.stream(rng, l, medium=SC.BENCH_MEDIUM), tau, i) for i, l in enumerate(L)],
                     ignore_index=True)
    tgt = pd.concat([clip_table(rng, SC.stream(rng, SC.T_LEN, scale=a, medium=0.4), tau, -1)
                     for a in rng.lognormal(0, 0.3, 20)], ignore_index=True)
    # supported keys: >= 20 pool windows from >= 5 pool clips AND >= 0.5 % of the target frames
    st = pool.groupby("key").agg(nw=("n", "size"), nv=("uid", "nunique"))
    fT = tgt.groupby("key").n.sum() / tgt.n.sum()
    keys = [k for k in fT.index if k in st.index and st.nw[k] >= 20 and st.nv[k] >= 5 and fT[k] >= 0.005]
    w = fT.reindex(keys).values
    w = w / w.sum()
    kix = {k: i for i, k in enumerate(keys)}
    pool = pool[pool.key.isin(keys)]
    H = len(keys)
    A = {}
    for c in ["n", "E", "ev"] + [f"{p}_{k}" for p in ("P1", "P2") for k in ("P", "TP", "caught", "fo")]:
        M = np.zeros((n_pool, H))
        np.add.at(M, (pool.uid.values, pool.key.map(kix).values), pool[c].values)
        A[c] = M
    out = {}

    def est(S, pol, m):                                 # S: dict col -> (..., H) sums
        num, den = NUMDEN[m]
        f = lambda x: S[x] if x in ("n", "E", "ev") else S[f"{pol}_{x}"]  # noqa: E731
        with np.errstate(invalid="ignore", divide="ignore"):
            nu, de = f(num) / S["n"], f(den) / S["n"]
            return (nu * w).sum(-1) / (de * w).sum(-1)

    truthS = {c: A[c].sum(0) for c in A}
    truth = {(p, m): float(est(truthS, p, m)) for p in ("P1", "P2") for m in NUMDEN}
    hits = {k: [] for k in truth}
    undefined = {k: 0 for k in truth}
    for r in range(R):
        idx = rng.integers(0, n_pool, V)
        samp = {c: A[c][idx] for c in A}
        Wb = rng.multinomial(V, np.full(V, 1.0 / V), size=B).astype(float)
        Sb = {c: Wb @ samp[c] for c in samp}
        S0 = {c: samp[c].sum(0) for c in samp}
        for k in truth:
            e0 = est(S0, *k)
            eb = est(Sb, *k)
            if not np.isfinite(e0) or np.isnan(eb).mean() > 0.01:
                undefined[k] += 1
                continue
            lo, hi = np.nanpercentile(eb, [2.5, 97.5])
            hits[k].append(lo <= truth[k] <= hi)
    for k in truth:
        h = np.array(hits[k], float)
        out[f"{k[0]}_{k[1]}"] = dict(truth=truth[k], R_defined=int(len(h)), undefined=undefined[k],
                                     coverage=float(h.mean()) if len(h) else None,
                                     mc_se=float(np.sqrt(h.mean() * (1 - h.mean()) / len(h))) if len(h) else None)
    cov = [v["coverage"] for v in out.values() if v["coverage"] is not None]
    print(f"(i) coverage done in {time.time() - t0:.0f}s: min {min(cov):.3f} max {max(cov):.3f}", flush=True)
    return dict(R=R, B=B, n_pool=n_pool, V=V, n_strata=H, tau=tau, cells=out,
                min_coverage=float(min(cov)), max_coverage=float(max(cov)))


# ================================================================== (ii-b) legacy run-local programme: implementation check
def brute(g, gprev, gnext, ea, ss, k, hold, obj, tpar=0.0):
    n = len(g)
    cap = k if k >= 0 else 1
    entries = [(0, 0)] if ss else [(gm, 0) for gm in range(cap + 1)] + [(0, e) for e in range(1, hold + 1)]
    seqs = set()
    for code in range(2 ** n):
        ex = np.array([(code >> i) & 1 for i in range(n)], np.int8)
        for gm0, et0 in entries:
            p = simulate_rule(ex, g, ss, k, hold, gm0, et0)
            seqs.add((p.tobytes(), 0 if ss else int(gm0 == 0)))
    lo, hi = np.inf, -np.inf
    for b, pp in seqs:
        p = np.frombuffer(b, np.int8)
        lo = min(lo, objective_value(p, g, gprev, gnext, ea, ss, obj, tpar, -1, pp))
        hi = max(hi, objective_value(p, g, gprev, gnext, ea, ss, obj, tpar, +1, pp))
    return lo, hi


def prefix_for(gm0, et0, hold):
    """Frames (g, forced decision) that bring the registered rule into entry state (gm0, et0)."""
    if et0 == 0:
        g = np.zeros(1 + gm0, np.int8)                 # one processed idle frame (segment start), gm0 skips
        return g
    g = np.zeros(1 + 1 + (hold - et0), np.int8)
    g[1] = 1                                           # processed event frame sets the hold to `hold`
    return g


def replay_actual(seq, g, ss, hold):
    """Is seq reproduced by policies._thresh (KR = 15) from some entry state? Score = +inf where seq = 1."""
    n = len(seq)
    entries = [(0, 0)] if ss else [(gm, 0) for gm in range(16)] + [(0, e) for e in range(1, hold + 1)]
    for gm0, et0 in entries:
        if ss:
            pre_g = np.zeros(0, np.int8)
        else:
            pre_g = prefix_for(gm0, et0, hold)
        npre = len(pre_g)
        sc = np.full(npre + n, -np.inf)
        if npre:
            sc[0] = np.inf
            if et0 > 0:
                sc[:npre] = np.inf                     # process the prefix: idle, event, then idle frames in hold
        sc[npre:][seq == 1] = np.inf
        gg = np.r_[pre_g, g].astype(np.int8)
        p = _thresh(sc, 0.0, gg, hold)
        if npre:
            # check the prefix produced the intended entry state
            gap, h = 0, 0
            for t in range(npre):
                if p[t]:
                    gap = 0
                    h = h - 1 if h > 0 else 0
                    if hold > 0 and gg[t] == 1:
                        h = hold
                else:
                    gap += 1
            if (gap, h) != (gm0, et0):
                continue
        if np.array_equal(p[npre:], seq):
            return True
    return False


def run_local_dp_check(rng, n_cases):
    t0 = time.time()
    rows, bad = 0, 0
    detail = dict(dp_vs_brute=0, admissible=0, replay_actual=0, value=0)
    for _ in range(n_cases):
        n = int(rng.integers(3, 12))
        k = int(rng.choice([-1, 2, 3, 15]))
        hold = int(rng.choice([0, 4])) if k == 15 else int(rng.choice([0, 2]))
        g = (rng.random(n) < rng.choice([0.2, 0.5, 0.8])).astype(np.int8)
        ss = bool(rng.integers(0, 2))
        gprev = 0 if ss else int(rng.integers(0, 2))
        gnext = int(rng.integers(0, 2))
        ea = bool(gnext or rng.integers(0, 2))
        obj = int(rng.integers(0, 5))
        tpar = float(rng.random()) if obj == 4 else 0.0
        lo, hi = brute(g, gprev, gnext, ea, ss, k, hold, obj, tpar)
        ok = True
        for sense, ref in ((1, hi), (-1, lo)):
            v, seq = dp_run(g, gprev, gnext, ea, ss, k, hold, obj, tpar, sense)
            if abs(v - ref) > 1e-9:
                detail["dp_vs_brute"] += 1; ok = False
            if not is_admissible(seq, g, ss, k, hold):
                detail["admissible"] += 1; ok = False
            vals = [objective_value(seq, g, gprev, gnext, ea, ss, obj, tpar, sense, pp) for pp in (0, 1)]
            if not any(abs(x - v) < 1e-9 for x in vals):
                detail["value"] += 1; ok = False
            if k == 15 and not replay_actual(seq, g, ss, hold):
                detail["replay_actual"] += 1; ok = False
        rows += 1
        bad += (not ok)
    # long runs: DP optimisers replayed through the registered code (no brute force possible)
    long_bad, long_n = 0, 0
    for _ in range(200):
        n = int(rng.integers(300, 1500))
        g = SC.stream(rng, n, burn=500, medium=0.15)
        hold = int(rng.choice([0, 4]))
        for obj in (0, 1, 2, 3):
            for sense in (1, -1):
                v, seq = dp_run(g, 0, 0, False, True, 15, hold, obj, 0.0, sense)
                ok = replay_actual(seq, g, True, hold) and abs(
                    objective_value(seq, g, 0, 0, False, True, obj, 0.0, sense, 0) - v) < 1e-9
                long_n += 1
                long_bad += (not ok)
    print(f"(ii-b) run-local programme, implementation check done in {time.time() - t0:.0f}s: {bad}/{rows} short "
          f"cases failed, {long_bad}/{long_n} long replays failed", flush=True)
    return dict(what="implementation check of the legacy run-local programme dp_run: DP vs brute force under the same "
                     "free-entry / free-completion convention (does not test sharpness)",
                n_cases=rows, n_failed=bad, failures=detail, long_replays=long_n, long_failed=long_bad)


# ================================================================== (ii-a) whole-segment exhaustive check
RULES_SMALL = [("backstop (P2, P4)", 3, 0), ("backstop (P2, P4)", 2, 0),
               ("backstop + hold (P3)", 3, 2), ("backstop + hold (P3)", 2, 1), ("backstop + hold (P3)", 4, 3),
               ("no backstop (P6, P7)", -1, 0)]
RULES_TRUE = [("backstop (P2, P4)", 15, 0), ("backstop + hold (P3)", 15, 4)]
MET5 = ["processed fraction", "frame recall", "event recall", "false opens", "precision"]


def rand_g(rng, n, long_events=False):
    p_on = float(rng.choice([0.1, 0.25, 0.5]))
    p_stay = float(rng.choice([0.9, 0.97]) if long_events else rng.choice([0.5, 0.75, 0.9]))
    g = np.zeros(n, np.int8)
    cur = int(rng.random() < 0.3)
    for t in range(n):
        g[t] = cur
        cur = int(rng.random() < (p_stay if cur else p_on))
    return g


def fixed_cases():
    """Boundary configurations (name, g, isU, window length). PC-1 and PC-2 are the counterexamples of
    reports/PROOF_CHECK_09_R2_r1.md; PC-2 has six idle frames in front in place of four, so that every window has six
    frames (the U run and the frames after it are those of the report: two event frames in the run, four after it).
    The next case is the same event with four frames in the run and two after it. The report's own layout of PC-2 (four
    idle frames, windows of two frames) is not in this set; it was checked separately (round-2 proof check, PC2-10):
    caught events [1, 1] by exhaustive search and by the whole-segment programme (docs/RELEASE_NOTES_R2.md)."""
    c = []
    c.append(("PC-1: event straddles the START of a U run", [1] * 6 + [1, 1, 0, 0, 0, 0], [0, 1], 6))
    c.append(("PC-2: event starting in a U run continues past its END", [0] * 6 + [0, 0, 0, 0, 1, 1] + [1, 1, 1, 1, 0, 0], [0, 1, 0], 6))
    c.append(("event with 4 frames in a U run and 2 after it, second U run after the event", [0] * 6 + [0, 0, 1, 1, 1, 1] + [1, 1, 0, 0, 0, 0] + [0] * 6, [0, 1, 0, 1], 6))
    c.append(("U run at the segment start, event at frame 0", [1, 1, 0, 0, 0, 0] + [0] * 6, [1, 0], 6))
    c.append(("U run at the segment start, idle", [0] * 6 + [0, 1, 1, 0, 0, 0], [1, 0], 6))
    c.append(("U run at the segment end, short last window", [0] * 6 + [0, 0, 1, 1, 1, 1] + [1, 1, 0], [0, 0, 1], 6))
    c.append(("U run at the segment end, event to the last frame", [0] * 6 + [0, 0, 0, 0, 1, 1] + [1, 1, 1, 1], [0, 1, 1], 6))
    c.append(("two U runs, supported window shorter than k + 1", [0, 0, 1, 1, 1, 0, 0, 1, 1, 1, 1, 0], [1, 0, 1, 0], 3))
    c.append(("two U runs, supported window shorter than the hold", [0, 1, 1, 0, 0, 0, 1, 1, 0, 0, 0, 0], [0, 1, 0, 1, 0, 1], 2))
    c.append(("event spans the supported window between two U runs", [0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 0, 0], [1, 0, 1], 4))
    # residual hold: the event before the run cannot be skipped (it starts the segment), so the hold it leaves
    # reaches into the run although g = 0 on the frame before the run
    c.append(("residual hold: forced event ends 1 frame before a U run", [1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0], [0, 1], 6))
    c.append(("residual hold: forced event ends 2 frames before a U run", [1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0], [0, 1], 6))
    c.append(("short event that can be skipped ends 2 frames before a U run", [0, 0, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0], [0, 1], 6))
    c.append(("chain of short events with short gaps into a U run", [0, 1, 0, 1, 0, 1, 1, 0, 1, 0, 0, 0], [0, 1], 6))
    c.append(("all windows unsupported", [0, 1, 1, 1, 1, 1, 0, 0, 0, 1, 0, 0], [1, 1, 1], 4))
    c.append(("one U window, event straddles both ends", [0, 0, 1, 1, 1, 1, 1, 1, 1, 1, 0, 0], [0, 1, 0], 4))
    c.append(("one U window, long idle around", [0] * 14, [0, 1, 0, 0], 4))
    c.append(("no unsupported window", [0, 1, 1, 0, 0, 0, 1, 0], [0, 0], 4))
    c.append(("alternating supported / unsupported windows of 2 frames", [1, 1, 0, 1, 1, 1, 0, 0, 1, 1, 1, 1], [0, 1, 0, 1, 0, 1], 2))
    return [(nm, np.array(g, np.int8), np.array(u, np.bool_), w) for nm, g, u, w in c]


def _u_from_wm(p, g, isU, win):
    m = window_metrics(p, g, win)
    return m[:, [1, 2, 5, 6]][isU].sum(0)              # P, TP, ev_caught, n_fo over the U windows


def check_one(g, isU, win, k, hold, a, b, rng, tally, legacy):
    """Compare the whole-segment programme with exhaustive search for one configuration. Returns the number of
    bound comparisons and of discrepancies; fills the tallies."""
    bf = brute_segment(g, isU, win, k, hold, a, b)
    ncmp = nbad = 0
    for j, obj in enumerate((0, 1, 2, 3)):
        for c, sense in enumerate((-1, 1)):
            v, _, _, seq = dp_segment(g, isU, win, k, hold, obj, 0.0, sense, True)
            ncmp += 1
            if abs(v - bf[j, c]) > 1e-9:
                nbad += 1
                tally["bound"][(MET5[j], "min" if sense < 0 else "max")] = tally["bound"].get((MET5[j], "min" if sense < 0 else "max"), 0) + 1
            # the optimiser is produced by the rule from the segment start ...
            if not np.array_equal(simulate_rule(seq, g, True, k, hold, 0, 0), seq):
                tally["optimiser_not_rule"] += 1
            # ... and the registered metric code gives the same value
            if abs(_u_from_wm(seq, g, isU, win)[j] - v) > 1e-9:
                tally["optimiser_value"] += 1
    for c, sense in enumerate((-1, 1)):
        r = ratio_extreme_segments(a, b, [(g, isU)], k, hold, sense, win=win)
        ncmp += 1
        if not abs(r - bf[4, c]) <= 1e-9:
            nbad += 1
            tally["bound"][(MET5[4], "min" if sense < 0 else "max")] = tally["bound"].get((MET5[4], "min" if sense < 0 else "max"), 0) + 1
    # counting routine vs the registered metric code, on random sequences of this configuration
    for _ in range(4):
        ex = (rng.random(len(g)) < rng.random()).astype(np.int8)
        pp = simulate_rule(ex, g, True, k, hold, 0, 0)
        tally["u_counts_cmp"] += 1
        if not np.allclose(np.array(u_counts(pp, g, isU, win)), _u_from_wm(pp, g, isU, win), atol=1e-12):
            tally["u_counts_bad"] += 1
    # legacy run-local relaxation (Dot 10): valid outer bound? attained?
    if legacy is not None:
        cells = np.where(isU, "U", "S")
        runs = [(g[r["a"]:r["b"]], r) for r in u_runs(g, cells, win)]
        for j, obj in enumerate((0, 1, 2, 3)):
            for c, sense in enumerate((-1, 1)):
                old = sum(run_extreme(gr, r, k, hold, obj, sense) for gr, r in runs)
                d = (old - bf[j, c]) * sense            # > 0: outer but not attained; < 0: NOT a valid bound
                key = (legacy, MET5[j], "min" if sense < 0 else "max")
                t = tally["legacy"].setdefault(key, [0, 0, 0])
                t[0 if abs(d) <= 1e-9 else (1 if d > 0 else 2)] += 1
        if runs:
            for c, sense in enumerate((-1, 1)):
                old = ratio_extreme(a, b, runs, k, hold, sense, iters=50)
                d = (old - bf[4, c]) * sense
                key = (legacy, MET5[4], "min" if sense < 0 else "max")
                t = tally["legacy"].setdefault(key, [0, 0, 0])
                t[0 if abs(d) <= 1e-7 else (1 if d > 0 else 2)] += 1
    return ncmp, nbad


def whole_segment_exhaustive(rng, n_random=1200, n_true=150, n_long=200):
    t0 = time.time()
    tally = dict(bound={}, optimiser_not_rule=0, optimiser_value=0, u_counts_cmp=0, u_counts_bad=0, legacy={})
    by_class = {}

    def add(cls, ncmp, nbad):
        c = by_class.setdefault(cls, dict(configurations=0, comparisons=0, discrepancies=0))
        c["configurations"] += 1
        c["comparisons"] += ncmp
        c["discrepancies"] += nbad

    # 1. fixed boundary configurations x every scaled-down rule
    fixed = fixed_cases()
    fixed_rows = []
    for nm, g, isU, win in fixed:
        bad_here = 0
        for cls, k, hold in RULES_SMALL:
            a = 1.0
            b = 2.0
            ncmp, nbad = check_one(g, isU, win, k, hold, a, b, rng, tally, cls)
            add(cls, ncmp, nbad)
            bad_here += nbad
        fixed_rows.append(dict(name=nm, rules=len(RULES_SMALL), discrepancies=bad_here))
    n_fixed = len(fixed) * len(RULES_SMALL)
    # 2. random configurations, scaled-down constants
    for _ in range(n_random):
        n = int(rng.integers(6, 15))
        win = int(rng.choice([2, 3, 4, 5]))
        g = rand_g(rng, n)
        nw = (n + win - 1) // win
        isU = rng.random(nw) < float(rng.choice([0.3, 0.5, 0.7]))
        if not isU.any():
            isU[int(rng.integers(0, nw))] = True
        cls, k, hold = RULES_SMALL[int(rng.integers(0, len(RULES_SMALL)))]
        b = float(rng.uniform(0.5, 8.0))
        a = b * float(rng.random())
        ncmp, nbad = check_one(g, isU, win, k, hold, a, b, rng, tally, cls)
        add(cls, ncmp, nbad)
    # 3. registered constants (k = 15, hold = 4) on short segments, exhaustive over 2^n patterns
    for _ in range(n_true):
        n = int(rng.integers(17, 21))
        win = int(rng.choice([5, 6, 7, 8]))
        g = rand_g(rng, n, long_events=bool(rng.integers(0, 2)))
        if rng.random() < 0.3:
            g[:] = 0                                    # idle segment: the backstop binds
            if rng.random() < 0.5:
                g[int(rng.integers(0, n))] = 1
        nw = (n + win - 1) // win
        isU = rng.random(nw) < 0.5
        if not isU.any():
            isU[int(rng.integers(0, nw))] = True
        cls, k, hold = RULES_TRUE[int(rng.integers(0, 2))]
        b = float(rng.uniform(0.5, 8.0))
        a = b * float(rng.random())
        ncmp, nbad = check_one(g, isU, win, k, hold, a, b, rng, tally, cls + ", registered constants")
        add(cls + ", registered constants", ncmp, nbad)
    # 4. long segments, registered constants. Each optimiser is replayed (a) through policies._thresh with the score
    #    +inf / -inf and (b) through the registered pipeline cue.normalise -> policies.p2 / p3 (r2_exploratory.p6 /
    #    p7) with the registered thresholds, fed with the cue path 255 on processed and 0 on skipped frames
    #    (Lemma 1). Closed forms are compared for P2 / P4 and for the rules without backstop.
    import cue as CU
    from policies import p2 as _p2, p3 as _p3
    from r2_exploratory import p6 as _p6, p7 as _p7
    opp = json.loads((REPO / "results" / "corrected" / "operating_points.json").read_text())
    ops = json.loads((REPO / "results" / "corrected" / "r2_ops.json").read_text())
    tau = dict(P2=opp["P2"]["tau"], P3=opp["P3"]["tau"], P6=ops["P6"]["tau"], P7=ops["P7"]["tau"])
    long_n = long_bad = cue_n = cue_bad = cf_n = cf_bad = 0
    for it in range(n_long):
        n = int(rng.integers(600, 3000))
        g = SC.stream(rng, n, burn=500, medium=0.15)
        nw = (n + WIN - 1) // WIN
        isU = rng.random(nw) < 0.5
        isU[0] = False
        if not isU.any():
            isU[-1] = True
        pol = ("P2", "P3", "P6", "P7")[it % 4]
        k, hold = {"P2": (15, 0), "P3": (15, 4), "P6": (-1, 0), "P7": (-1, 0)}[pol]
        vals = {}
        for j, obj in enumerate((0, 1, 2, 3)):
            for sense in (-1, 1):
                v, _, _, seq = dp_segment(g, isU, WIN, k, hold, obj, 0.0, sense, True)
                ok = abs(_u_from_wm(seq, g, isU, WIN)[j] - v) < 1e-9
                if k == 15:
                    sc = np.where(seq == 1, np.inf, -np.inf)
                    ok = ok and np.array_equal(_thresh(sc, 0.0, g, hold), seq)
                else:
                    ok = ok and np.array_equal(simulate_rule(seq, g, True, k, hold, 0, 0), seq)
                long_n += 1
                long_bad += (not ok)
                mad = np.where(seq == 1, 255.0, 0.0)
                mad[0] = np.nan                         # frame 0 has no cue
                dn, _ = CU.normalise(mad, mad)
                if pol == "P2":
                    pc = _p2(dn, tau["P2"], g)
                elif pol == "P3":
                    pc = _p3(dn, tau["P3"], g)
                elif pol == "P6":
                    pc = _p6(mad, g, tau["P6"])
                else:
                    pc = _p7(dn, g, tau["P7"])
                cue_n += 1
                cue_bad += (not np.array_equal(pc, seq))
                vals[(obj, sense)] = v
        if hold == 0:
            q = 16 if k == 15 else 10 ** 9              # no backstop: nothing is forced after frame 0
            cells = np.where(isU, "U", "S")
            mnP = mnTP = mnC = mxP = mxTP = mxC = 0
            for r in u_runs(g, cells, WIN):
                a_, b_ = r["a"], r["b"]
                mnP += (b_ - a_) // q
                mxP += b_ - a_
                t = a_
                while t < b_:
                    if g[t] == 1:
                        e = t
                        while e < b_ and g[e] == 1:
                            e += 1
                        mnTP += (e - t) // q            # event frames of one event inside the run
                        mxTP += e - t
                        if g[t - 1] == 0:               # the event starts in the run (t >= a_ > 0)
                            full = e
                            while full < n and g[full] == 1:
                                full += 1
                            mnC += int(full - t >= q)   # full length, including frames after the run
                            mxC += 1
                        t = e
                    else:
                        t += 1
            for (obj, sense), ref in (((0, -1), mnP), ((0, 1), mxP), ((1, -1), mnTP), ((1, 1), mxTP),
                                      ((2, -1), mnC), ((2, 1), mxC)):
                cf_n += 1
                cf_bad += abs(vals[(obj, sense)] - ref) > 1e-9
    tot_cfg = sum(c["configurations"] for c in by_class.values())
    tot_cmp = sum(c["comparisons"] for c in by_class.values())
    tot_bad = sum(c["discrepancies"] for c in by_class.values())
    leg = [dict(rule=k[0], metric=k[1], bound=k[2], attained=v[0], outer_not_attained=v[1], invalid=v[2])
           for k, v in sorted(tally["legacy"].items())]
    print(f"(ii-a) whole-segment exhaustive check done in {time.time() - t0:.0f}s: {tot_cfg} configurations "
          f"({n_fixed} fixed, {n_random} random, {n_true} registered constants), {tot_cmp} bound comparisons, "
          f"{tot_bad} discrepancies; optimiser not rule-produced {tally['optimiser_not_rule']}, optimiser value "
          f"{tally['optimiser_value']}; counting routine {tally['u_counts_bad']}/{tally['u_counts_cmp']}; long replays "
          f"{long_bad}/{long_n}; cue-path replays {cue_bad}/{cue_n}; closed forms {cf_bad}/{cf_n}", flush=True)
    return dict(what="bounds of dp_segment (+ Dinkelbach ratio) vs min / max over every exceedance pattern of the whole "
                     "segment run through the rule; counts by a routine written from policies.window_metrics",
                seed_stream="SeedSequence(SEED).spawn(5)[4]",
                n_configurations=tot_cfg, n_fixed=n_fixed, n_random=n_random, n_registered_constants=n_true,
                n_comparisons=tot_cmp, n_discrepancies=tot_bad,
                discrepancies_by_metric={f"{k[0]} ({k[1]})": v for k, v in tally["bound"].items()},
                by_rule_class=by_class, fixed_cases=fixed_rows,
                optimiser_not_produced_by_rule=tally["optimiser_not_rule"],
                optimiser_value_mismatch_registered_metric_code=tally["optimiser_value"],
                counting_routine_comparisons=tally["u_counts_cmp"], counting_routine_mismatches=tally["u_counts_bad"],
                long_replays=long_n, long_failed=long_bad, cue_path_replays=cue_n, cue_path_failed=cue_bad,
                cue_path_thresholds=tau, closed_form_comparisons=cf_n, closed_form_mismatches=cf_bad,
                legacy_run_local_relaxation=leg)


# ================================================================== (iii) Proposition 2 counterexample
CUE = {"B": dict(sig=0.4, pe=0.7, sh=2.0, scale=1.0),
       "shape": dict(sig=0.6, pe=0.5, sh=1.5, scale=1.0),
       "scale": dict(sig=0.4, pe=0.7, sh=2.0, scale=3.0)}


def raw_cue(rng, g, c):
    n = len(g)
    d = np.exp(c["sig"] * rng.standard_normal(n)) + g * (rng.random(n) < c["pe"]) * (c["sh"] + rng.exponential(1, n))
    return c["scale"] * d


def normalise(d):
    s = pd.Series(d)
    med = s.rolling(1800, min_periods=1).median().shift(1)
    med.iloc[:1] = s.iloc[:1]
    dn = (s / np.maximum(med, 0.1)).to_numpy()
    dn[0] = np.inf
    return dn


def F_idle(tau, c):
    return float(stats.norm.cdf(np.log(tau / c["scale"]) / c["sig"]))


def G_event(tau, c):
    t = tau / c["scale"]
    bump = integrate.quad(lambda e: stats.norm.cdf(np.log(max(t - c["sh"] - e, 1e-300)) / c["sig"]) * np.exp(-e),
                          0, max(t - c["sh"], 0.0))[0] if t > c["sh"] else 0.0
    return float((1 - c["pe"]) * stats.norm.cdf(np.log(t) / c["sig"]) + c["pe"] * bump)


def rho(q, k):
    return q / (1 - (1 - q) ** (k + 1))


def key_fine(g):
    """Finer event-history stratification: S, number of event frames (10 bins), D, R in 10 log bins, C."""
    wt = ST.window_table(g)
    E = np.bincount(np.arange(len(g)) // WIN, weights=g, minlength=len(wt))
    n = len(g)
    idx = np.where(g == 1, np.arange(n), -1)
    la = np.maximum.accumulate(idx)
    rb = []
    for a in wt.w_start.values:
        l = la[a - 1] if a > 0 else -1
        rb.append("c" if l < 0 else str(int(np.digitize(a - 1 - l, np.geomspace(1, 30000, 10)))))
    return (wt.S + "|" + pd.Series(np.minimum(E // 30, 9).astype(int)).astype(str).values + "|" + wt.D + "|" +
            np.array(rb) + "|C" + wt.C.astype(str)).values, wt.key.values


TAU_RAW, TAU_N, K1 = 2.5, 3.0, 10


def policies_for(g, d, dn):
    n = len(g)
    out = {}
    out["thr"] = wm(simulate_rule((d > TAU_RAW).astype(np.int8), g, True, -1, 0, 0, 0), g)
    out["thr_bs"] = wm(simulate_rule((d > TAU_RAW).astype(np.int8), g, True, 15, 0, 0, 0), g)
    out["P2"] = wm(_thresh(dn, TAU_N, g, 0), g)
    out["P1"] = np.mean([wm(((np.arange(n) - f) % K1 == 0).astype(np.int8) | (np.arange(n) == 0), g)
                         for f in range(K1)], axis=0)
    out["P5"] = wm(simulate_rule(np.zeros(n, np.int8), g, True, 9, 15, 0, 0), g)
    return out


def side_tables(rng, L, cuename):
    rows = []
    for i, l in enumerate(L):
        g = SC.stream(rng, int(l), medium=SC.BENCH_MEDIUM)
        d = raw_cue(rng, g, CUE[cuename])
        dn = normalise(d)
        fine, reg = key_fine(g)
        for pn, m in policies_for(g, d, dn).items():
            df = pd.DataFrame(m, columns=MC)
            df["pol"], df["reg"], df["fine"], df["none"], df["uid"] = pn, reg, fine, "all", i
            df["S"] = [k.split("|")[0] for k in reg]
            df["R"] = [k.split("|")[2] for k in reg]
            rows.append(df)
    return pd.concat(rows, ignore_index=True)


def transport(b, t, strat, num, den):
    bs = b.groupby(strat)[list(dict.fromkeys(["n", num, den]))].sum()
    ts = t.groupby(strat).n.sum()
    common = ts.index.intersection(bs.index[bs.n > 0])
    w = ts.reindex(common).values
    nu = (bs[num] / bs.n).reindex(common).values
    de = (bs[den] / bs.n).reindex(common).values
    cover = ts.reindex(common).sum() / ts.sum()
    tc = t[t[strat].isin(common)]
    obs = tc[num].sum() / tc[den].sum()                 # observed on the transportable (common-support) part
    return float((w @ nu) / (w @ de)), float(obs), float(cover)


def counterexample(rng, R, n_src=60, n_tgt=30):
    t0 = time.time()
    res = {}
    for tname in ("shape", "scale"):
        acc = {}
        for r in range(R):
            Lb = np.exp(rng.uniform(np.log(250), np.log(3000), n_src)).astype(int)
            Lt = np.exp(rng.uniform(np.log(250), np.log(3000), n_tgt)).astype(int)   # same segment-length law
            b = side_tables(rng, Lb, "B")
            t = side_tables(rng, Lt, tname)
            for pol in ("thr", "thr_bs", "P2", "P1", "P5"):
                bp_, tp_ = b[b.pol == pol], t[t.pol == pol]
                for m in ("proc", "frec", "prec", "erec"):
                    num, den = NUMDEN[m]
                    num = {"caught": "caught", "ev": "ev"}.get(num, num)
                    for strat in ("none", "reg", "fine"):
                        tr, obs, cov = transport(bp_, tp_, strat, num, den)
                        acc.setdefault((pol, m, strat), []).append((tr - obs, cov))
                # backstop idle regime: idle windows at least 300 frames after the last event, not segment-censored
                if pol == "thr_bs":
                    sel = lambda x: x[(x.S == "idle") & x.R.isin(["300-1800", "1800-18k", "gt18k"])]  # noqa: E731
                    bi, ti = sel(bp_), sel(tp_)
                    acc.setdefault(("thr_bs", "proc_idle", "B"), []).append((bi.P.sum() / bi.n.sum(), 1.0))
                    acc.setdefault(("thr_bs", "proc_idle", "T"), []).append((ti.P.sum() / ti.n.sum(), 1.0))
            if r % 100 == 0:
                print(f"  (iii) {tname} rep {r} ({time.time() - t0:.0f}s)", flush=True)
        cB, cT = CUE["B"], CUE[tname]
        # target duty cycle (population) for the closed form: estimated from the pooled target replicates
        res[tname] = dict(cue_source=cB, cue_target=cT, cells={})
        for k, v in acc.items():
            a = np.array(v)
            res[tname]["cells"]["|".join(k)] = dict(mean=float(a[:, 0].mean()), sd=float(a[:, 0].std(ddof=1)),
                                                    mc_se=float(a[:, 0].std(ddof=1) / np.sqrt(len(a))),
                                                    coverage_of_target_frames=float(a[:, 1].mean()), R=len(a))
        qB, qT = 1 - F_idle(TAU_RAW, cB), 1 - F_idle(TAU_RAW, cT)
        GB, GT = 1 - G_event(TAU_RAW, cB), 1 - G_event(TAU_RAW, cT)
        res[tname]["closed_form"] = dict(
            Fbar_B=qB, Fbar_T=qT, Gbar_B=GB, Gbar_T=GT,
            frec_bias_thr=GB - GT,                       # transported - observed = Gbar_B - Gbar_T
            proc_bias_thr_given_duty="(1 - dbar)(Fbar_B - Fbar_T) + dbar (Gbar_B - Gbar_T)",
            rho_B=rho(qB, 15), rho_T=rho(qT, 15), proc_idle_bias_thr_bs=rho(qB, 15) - rho(qT, 15))
        print(f"(iii) {tname} done in {time.time() - t0:.0f}s", flush=True)
    return res


def duty(rng, n=400):
    L = np.exp(rng.uniform(np.log(250), np.log(3000), n)).astype(int)
    g = np.concatenate([SC.stream(rng, int(l), medium=SC.BENCH_MEDIUM) for l in L])
    return float(g.mean())


def main():
    ss = np.random.SeedSequence(SEED)
    r1, r2, r3, r4, r5 = [np.random.default_rng(s) for s in ss.spawn(5)]   # the first four streams are those of Dot 10
    if len(sys.argv) > 1 and sys.argv[1] == "ii":
        out = json.loads(OUT.read_text())
        out.pop("attainment", None)
        out["whole_segment_exhaustive"] = whole_segment_exhaustive(r5)
        out["run_local_dp_check"] = run_local_dp_check(r2, 1000)
        OUT.write_text(json.dumps(out, indent=1, default=float))
        print(json.dumps({k: v for k, v in out["whole_segment_exhaustive"].items()
                          if k not in ("fixed_cases", "legacy_run_local_relaxation")}, indent=1, default=float))
        print(pd.DataFrame(out["whole_segment_exhaustive"]["legacy_run_local_relaxation"]).to_string(index=False))
        return
    R_cov = int(sys.argv[1]) if len(sys.argv) > 1 else 1000
    R_cex = int(sys.argv[2]) if len(sys.argv) > 2 else 1000
    out = dict(seed=SEED, note="exploratory synthetic checks for the Dot 10 revision; no real data")
    out["whole_segment_exhaustive"] = whole_segment_exhaustive(r5)
    out["run_local_dp_check"] = run_local_dp_check(r2, 1000)
    out["coverage"] = coverage(r1, R_cov)
    cex = counterexample(r3, R_cex)
    dbar = duty(r4, 2000)
    for tname, v in cex.items():
        cf = v["closed_form"]
        cf["duty_cycle_population"] = dbar
        cf["proc_bias_thr"] = (1 - dbar) * (cf["Fbar_B"] - cf["Fbar_T"]) + dbar * (cf["Gbar_B"] - cf["Gbar_T"])
        ratio_B = dbar * cf["Gbar_B"] / ((1 - dbar) * cf["Fbar_B"] + dbar * cf["Gbar_B"])
        ratio_T = dbar * cf["Gbar_T"] / ((1 - dbar) * cf["Fbar_T"] + dbar * cf["Gbar_T"])
        cf["prec_bias_thr"] = ratio_B - ratio_T
    out["counterexample"] = cex
    OUT.write_text(json.dumps(out, indent=1, default=float))
    print(json.dumps({k: (v if k != "counterexample" else {t: {"closed_form": x["closed_form"]} for t, x in v.items()})
                      for k, v in out.items() if k != "coverage"}, indent=1, default=float))
    print(json.dumps({k: out["coverage"]["cells"][k]["coverage"] for k in out["coverage"]["cells"]}, indent=1))


if __name__ == "__main__":
    main()
