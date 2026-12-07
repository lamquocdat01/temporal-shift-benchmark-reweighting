"""Theorem 3 (bounds on the unsupported mass) of the revised paper: dynamic programmes over admissible decisions.

Two programmes live here.

1. dp_segment (P1_FIX round 1, 2026-12-06; used for every bound reported in the paper).
   Model M (paper Sec. III-E, reports/PROOF_NOTES_09_R2.md Sec. 3):
     * the target event indicator g_t is observed on every frame of a segment;
     * the policy's score is unrestricted on the WHOLE segment, so the decision sequence of a segment ranges over
       the sequences the rule can produce (Lemma 1): frame 0 is processed; backstop k: never more than k consecutive
       skipped frames (k = 15 for P2-P4, none for P6/P7); hold H (P3: 4): the H frames after a processed event frame
       are processed (a processed event frame inside the hold restarts it);
     * counts are attributed as in policies.window_metrics (events and processed runs to the window of their first
       frame); only counts attributed to unsupported (U) windows enter the objective. Decisions on supported
       windows carry the rule's state and complete events / processed runs, but add nothing to the objective.
   The minimum and maximum over whole-segment sequences are exact (Bellman recursion along the segment), so no
   assumption on the state at the start of a U run or on what happens after it is needed.

2. dp_run (Dot 10, commit be47d7d; kept for the before/after comparison and as an implementation check).
   Run-local RELAXATION: on a maximal run of U windows the entry state (skip counter, hold counter) and the
   completion after the run are treated as free. This contains every whole-segment sequence, so its bounds are
   valid, but they are not attained when the observed g outside the run restricts the entry state (hold, proof
   check PC-1) or forces an event that starts in the run to be caught after it (backstop, PC-2).

For a ratio with a policy-dependent denominator (precision) the extreme ratio solves a parametric programme
(Dinkelbach): ratio_extreme_segments iterates on dp_segment, ratio_extreme (legacy) bisects over dp_run.

Objectives (obj): 0 processed frames, 1 processed event frames (TP), 2 caught attributed events,
                  3 attributed false opens (processed runs without an event frame), 4 sum p_t (g_t - t_par).
"""
from __future__ import annotations
import itertools

import numpy as np
from numba import njit

NEG = -1e18


# ------------------------------------------------------------------ whole-segment programme (Theorem 3)
@njit(cache=True)
def _attr_u(g, isU, win):
    """attr[t] = 1 if frame t belongs to an event whose first frame lies in a U window."""
    n = len(g)
    out = np.zeros(n, np.int8)
    cur = 0
    for t in range(n):
        if g[t] == 1:
            if t == 0 or g[t - 1] == 0:
                cur = 1 if isU[t // win] else 0
            out[t] = cur
        else:
            cur = 0
    return out


@njit(cache=True)
def dp_segment(g, isU, win, k, hold, obj, tpar, sense, want_seq):
    """Extreme (sense = +1 max, -1 min) of the U-attributed objective over every decision sequence of ONE segment
    that the rule (backstop k, hold) can produce. isU[w] flags the unsupported windows (frame t is in window
    t // win). Returns (objective value, TP in U of the optimiser, P in U of the optimiser, optimal sequence)."""
    n = len(g)
    backstop = k >= 0
    cap = k if backstop else 1
    G, Hh = cap + 1, hold + 1
    F = 2 if (obj == 2 or obj == 3) else 1
    attr = _attr_u(g, isU, win)
    V = np.full((G, Hh, F), NEG)
    ATP = np.zeros((G, Hh, F))
    AP = np.zeros((G, Hh, F))
    V[0, 0, 0] = 0.0                                   # state before frame 0; frame 0 is forced below
    nb = n if want_seq else 1
    bp = np.full((nb, G, Hh, F), -1, np.int64)
    for t in range(n):
        W = np.full((G, Hh, F), NEG)
        WTP = np.zeros((G, Hh, F))
        WP = np.zeros((G, Hh, F))
        gt = g[t]
        u = 1.0 if isU[t // win] else 0.0
        ev_start = gt == 1 and (t == 0 or g[t - 1] == 0)
        for gm in range(G):
            for et in range(Hh):
                for f in range(F):
                    v = V[gm, et, f]
                    if v <= NEG / 2:
                        continue
                    forced = (t == 0) or (backstop and gm >= k) or (et > 0)
                    fc = f
                    if obj == 2 and (gt == 0 or ev_start):
                        fc = 0                          # flag "current event already caught" resets
                    for act in range(2):                # 1 = process, 0 = skip
                        if act == 0 and forced:
                            continue
                        r = 0.0
                        nf = fc
                        dtp, dpp = 0.0, 0.0
                        if act == 1:
                            ngm = 0
                            ne = et - 1 if et > 0 else 0
                            if hold > 0 and gt == 1:
                                ne = hold
                            dpp = u
                            dtp = u * gt
                            if obj == 0:
                                r = u
                            elif obj == 1:
                                r = u * gt
                            elif obj == 4:
                                r = u * (gt - tpar)
                            elif obj == 2:
                                if gt == 1:
                                    if fc == 0 and attr[t] == 1:
                                        r = 1.0
                                    nf = 1
                            elif obj == 3:
                                # flag 1: the current processed run started in a U window, no event frame so far
                                if t == 0 or gm > 0:
                                    nf = 1 if (u > 0 and gt == 0) else 0
                                else:
                                    nf = f if gt == 0 else 0
                        else:
                            ngm = gm + 1 if gm + 1 <= cap else cap
                            ne = et
                            if obj == 3:
                                if f == 1:
                                    r = 1.0             # the attributed run ends here without an event frame
                                nf = 0
                        val = v + sense * r
                        if val > W[ngm, ne, nf]:
                            W[ngm, ne, nf] = val
                            WTP[ngm, ne, nf] = ATP[gm, et, f] + dtp
                            WP[ngm, ne, nf] = AP[gm, et, f] + dpp
                            if want_seq:
                                bp[t, ngm, ne, nf] = ((gm * Hh + et) * F + f) * 2 + act
        V, ATP, AP = W, WTP, WP
    best, bi = NEG, -1
    btp, bpp = 0.0, 0.0
    for gm in range(G):
        for et in range(Hh):
            for f in range(F):
                v = V[gm, et, f]
                if v <= NEG / 2:
                    continue
                if obj == 3 and f == 1:
                    v = v + sense * 1.0                 # a run that reaches the segment end ends there
                if v > best:
                    best, bi = v, (gm * Hh + et) * F + f
                    btp, bpp = ATP[gm, et, f], AP[gm, et, f]
    seq = np.zeros(n, np.int8)
    if want_seq and n > 0:
        s = bi
        for t in range(n - 1, -1, -1):
            f = s % F
            et = (s // F) % Hh
            gm = s // (F * Hh)
            code = bp[t, gm, et, f]
            seq[t] = code % 2
            s = code // 2
    return sense * best, btp, bpp, seq


def segment_extreme(g, isU, k, hold, obj, sense, tpar=0.0, win=300):
    v, _, _, _ = dp_segment(np.asarray(g, np.int8), np.asarray(isU, np.bool_), win, k, hold, obj, tpar, sense, False)
    return v


def ratio_extreme_segments(a, b, segs, k, hold, sense, win=300, tol=1e-12, max_iter=100):
    """Extreme of (a + TP_U) / (b + P_U) over whole-segment sequences (sense = +1 max, -1 min); segs is a list of
    (g, isU). Dinkelbach: t <- (a + TP*) / (b + P*) with (TP*, P*) the counts of an optimiser of TP - t P. Every
    iterate after the first is the ratio of a feasible sequence; the iteration is monotone and stops at the
    optimum. Returns nan when the denominator of the optimiser is not positive. That can happen only outside the
    assumption Q_S + P_U > 0 of Theorem 3 (b = 0 and an optimiser with P_U = 0), where the ratio may still be defined
    on other sequences; on the footage b > 0. If the tolerance is not met within max_iter iterations the current
    iterate is returned without a warning (round-2 proof check, PC2-5; docs/RELEASE_NOTES_R2.md)."""
    segs = [(np.asarray(g, np.int8), np.asarray(u, np.bool_)) for g, u in segs]
    t = a / b if b > 0 else 0.5
    for _ in range(max_iter):
        tp = pp = 0.0
        for g, u in segs:
            _, x, y, _ = dp_segment(g, u, win, k, hold, 4, t, sense, False)
            tp += x
            pp += y
        if b + pp <= 0:
            return np.nan
        tn = (a + tp) / (b + pp)
        if abs(tn - t) <= tol:
            return tn
        t = tn
    return t


@njit(cache=True)
def u_counts(p, g, isU, win):
    """Counts attributed to U windows for one decision sequence, written from the definitions of
    policies.window_metrics (not from the programme above): P, TP, caught events, false opens."""
    n = len(g)
    P = TP = caught = fo = 0.0
    for t in range(n):
        if p[t] == 1 and isU[t // win]:
            P += 1.0
            TP += g[t]
    t = 0
    while t < n:                                        # events: maximal runs of g = 1
        if g[t] == 1:
            e = t
            hit = 0
            while e < n and g[e] == 1:
                if p[e] == 1:
                    hit = 1
                e += 1
            if isU[t // win]:
                caught += hit
            t = e
        else:
            t += 1
    t = 0
    while t < n:                                        # processed runs: maximal runs of p = 1
        if p[t] == 1:
            e = t
            has = 0
            while e < n and p[e] == 1:
                if g[e] == 1:
                    has = 1
                e += 1
            if isU[t // win] and has == 0:
                fo += 1.0
            t = e
        else:
            t += 1
    return P, TP, caught, fo


@njit(cache=True)
def brute_segment(g, isU, win, k, hold, a, b):
    """Exhaustive search over EVERY exceedance pattern of the whole segment through the rule (simulate_rule, from
    the segment start): min and max of P, TP, caught, false opens in U, and of (a + TP) / (b + P).
    Returns an array (5, 2): rows P, TP, caught, fo, ratio; columns min, max."""
    n = len(g)
    out = np.empty((5, 2))
    out[:, 0] = 1e18
    out[:, 1] = -1e18
    ex = np.zeros(n, np.int8)
    for code in range(1 << n):
        for i in range(n):
            ex[i] = (code >> i) & 1
        p = simulate_rule(ex, g, True, k, hold, 0, 0)
        P, TP, c, fo = u_counts(p, g, isU, win)
        vals = (P, TP, c, fo)
        for j in range(4):
            if vals[j] < out[j, 0]:
                out[j, 0] = vals[j]
            if vals[j] > out[j, 1]:
                out[j, 1] = vals[j]
        if b + P > 0:
            r = (a + TP) / (b + P)
            if r < out[4, 0]:
                out[4, 0] = r
            if r > out[4, 1]:
                out[4, 1] = r
    return out


# ------------------------------------------------------------------ run-local relaxation (Dot 10, legacy)
@njit(cache=True)
def _event_attr(g, gprev):
    """attr[t] = 1 if frame t belongs to an event whose first frame lies inside the run; start[t] = 1 if an
    event starts at t (relative to the frame before the run)."""
    n = len(g)
    attr = np.zeros(n, np.int8)
    start = np.zeros(n, np.int8)
    cur = 0
    for t in range(n):
        if g[t] == 1:
            prev = gprev if t == 0 else g[t - 1]
            if prev == 0:
                start[t] = 1
                cur = 1
            elif t == 0:
                cur = 0            # event started before the run: attributed to an earlier (supported) window
            attr[t] = cur
        else:
            cur = 0
    return attr, start


@njit(cache=True)
def dp_run(g, gprev, gnext, event_after, seg_start, k, hold, obj, tpar, sense, want_seq=True):
    """LEGACY run-local relaxation (free entry state and free completion after the run): optimal value of
    sense * objective over admissible sequences of one U run (sense = +1 max, -1 min).
    Returns (value_of_objective, argopt sequence)."""
    n = len(g)
    backstop = k >= 0
    cap = k if backstop else 1
    G, Hh = cap + 1, hold + 1
    F = 3 if obj == 3 else (2 if obj == 2 else 1)
    attr, start = _event_attr(g, gprev)
    V = np.full((G, Hh, F), NEG)
    # back-pointers: for each frame and state, (prev state index, action)
    nb = n if want_seq else 1
    bp = np.full((nb, G, Hh, F), -1, np.int64)
    if seg_start:
        V[0, 0, 0] = 0.0                           # fresh state; frame 0 is forced below
    else:
        for gm in range(G):
            V[gm, 0, 0] = 0.0
        for et in range(1, Hh):
            V[0, et, 0] = 0.0
    for t in range(n):
        W = np.full((G, Hh, F), NEG)
        gt = g[t]
        for gm in range(G):
            for et in range(Hh):
                for f in range(F):
                    v = V[gm, et, f]
                    if v <= NEG / 2:
                        continue
                    forced = (t == 0 and seg_start) or (backstop and gm >= k) or (et > 0)
                    # current-event flag after a possible event start at t
                    fc = f
                    if obj == 2:
                        if gt == 1 and start[t] == 1:
                            fc = 0
                        if gt == 0:
                            fc = 0
                    for act in range(2):            # 1 = process, 0 = skip
                        if act == 0 and forced:
                            continue
                        r = 0.0
                        nf = fc
                        if act == 1:
                            ngm = 0
                            ne = et - 1 if et > 0 else 0
                            if hold > 0 and gt == 1:
                                ne = hold
                            if obj == 0:
                                r = 1.0
                            elif obj == 1:
                                r = 1.0 * gt
                            elif obj == 4:
                                r = gt - tpar
                            elif obj == 2:
                                if gt == 1:
                                    if attr[t] == 1 and fc == 0:
                                        r = 1.0
                                    nf = 1
                            elif obj == 3:
                                new_run = (t == 0 and seg_start) or gm > 0
                                if new_run:
                                    nf = 2 if gt == 1 else 1
                                else:
                                    nf = f
                                    if f == 1 and gt == 1:
                                        nf = 2
                        else:
                            ngm = gm + 1 if gm + 1 <= cap else cap
                            ne = et
                            if obj == 3:
                                if gm == 0 and f == 1 and not (t == 0 and seg_start):
                                    r = 1.0                    # attributed run ended without an event frame
                                nf = 0 if gm == 0 else f
                        val = v + sense * r
                        if val > W[ngm, ne, nf]:
                            W[ngm, ne, nf] = val
                            if want_seq:
                                bp[t, ngm, ne, nf] = ((gm * Hh + et) * F + f) * 2 + act
        V = W
    # terminal adjustments (unconstrained continuation after the run)
    best, bi = NEG, -1
    for gm in range(G):
        for et in range(Hh):
            for f in range(F):
                v = V[gm, et, f]
                if v <= NEG / 2:
                    continue
                add = 0.0
                if obj == 2 and n > 0 and g[n - 1] == 1 and gnext == 1 and attr[n - 1] == 1 and f == 0:
                    add = 1.0 if sense > 0 else 0.0                       # catch it after the run (max only)
                if obj == 3 and gm == 0 and f == 1:
                    if sense > 0 or not event_after:
                        add = 1.0                                        # run must (max) / can only (min) end empty
                val = v + sense * add
                if val > best:
                    best, bi = val, (gm * Hh + et) * F + f
    # back-track the optimal sequence
    seq = np.zeros(n, np.int8)
    if not want_seq:
        return sense * best, seq
    s = bi
    for t in range(n - 1, -1, -1):
        f = s % F
        et = (s // F) % Hh
        gm = s // (F * Hh)
        code = bp[t, gm, et, f]
        seq[t] = code % 2
        s = code // 2
    return sense * best, seq


# ------------------------------------------------------------------ policy rule (for checks)
@njit(cache=True)
def simulate_rule(exceed, g, seg_start, k, hold, gm0, et0):
    """The registered policy rule (policies._thresh) driven by an exceedance pattern, from entry state (gm0, et0)."""
    n = len(exceed)
    p = np.zeros(n, np.int8)
    gap, h = gm0, et0
    for t in range(n):
        take = (t == 0 and seg_start) or (k >= 0 and gap >= k) or h > 0 or exceed[t] == 1
        if take:
            p[t] = 1
            gap = 0
            h = h - 1 if h > 0 else 0
            if hold > 0 and g[t] == 1:
                h = hold
        else:
            gap += 1
    return p


def objective_value(p, g, gprev, gnext, event_after, seg_start, obj, tpar, sense, prev_processed):
    """Attributed objective of a given sequence, with the same continuation convention as dp_run."""
    n = len(g)
    attr, start = _event_attr(np.asarray(g, np.int8), gprev)
    if obj == 0:
        return float(p.sum())
    if obj == 1:
        return float((p * g).sum())
    if obj == 4:
        return float((p * (g - tpar)).sum())
    if obj == 2:
        tot, caught = 0.0, 0
        for t in range(n):
            if g[t] == 1:
                if start[t]:
                    caught = 0
                if p[t] and attr[t] and not caught:
                    tot += 1
                if p[t]:
                    caught = 1
            else:
                caught = 0
        if g[n - 1] == 1 and gnext == 1 and attr[n - 1] == 1 and not caught and sense > 0:
            tot += 1
        return tot
    # obj 3
    tot, a = 0.0, 0
    prev = prev_processed
    for t in range(n):
        if p[t]:
            if (t == 0 and seg_start) or not prev:
                a = 2 if g[t] else 1
            elif a == 1 and g[t]:
                a = 2
            prev = 1
        else:
            if prev and a == 1 and not (t == 0 and seg_start):
                tot += 1
            a = 0
            prev = 0
    if prev and a == 1 and (sense > 0 or not event_after):
        tot += 1
    return tot


def bruteforce(g, gprev, gnext, event_after, seg_start, k, hold, obj, tpar=0.0):
    """min and max over every exceedance pattern and every entry state, through the policy rule itself."""
    g = np.asarray(g, np.int8)
    n = len(g)
    cap = k if k >= 0 else 1
    entries = [(0, 0)] if seg_start else [(gm, 0) for gm in range(cap + 1)] + [(0, e) for e in range(1, hold + 1)]
    lo, hi = np.inf, -np.inf
    for bits in itertools.product((0, 1), repeat=n):
        ex = np.array(bits, np.int8)
        for gm0, et0 in entries:
            p = simulate_rule(ex, g, seg_start, k, hold, gm0, et0)
            prevp = 0 if seg_start else int(gm0 == 0)
            lo = min(lo, objective_value(p, g, gprev, gnext, event_after, seg_start, obj, tpar, -1, prevp))
            hi = max(hi, objective_value(p, g, gprev, gnext, event_after, seg_start, obj, tpar, +1, prevp))
    return lo, hi


def is_admissible(p, g, seg_start, k, hold):
    """Characterisation of Lemma 1 (paper): segment start processed, zero runs <= k, hold respected.
    For a run that does not start a segment: leading zeros <= k (entry skip counter 0)."""
    n = len(p)
    if seg_start and p[0] != 1:
        return False
    run = 0
    for t in range(n):
        if p[t] == 0:
            run += 1
            if k >= 0 and run > k:
                return False
        else:
            run = 0
            if hold > 0 and g[t] == 1:
                for j in range(1, hold + 1):
                    if t + j < n and p[t + j] != 1:
                        return False
    return True


def realise(p, g, seg_start, k, hold):
    """Score sequence that makes the policy rule reproduce p from entry state (0, 0): score > tau exactly where p = 1."""
    ex = np.asarray(p, np.int8).copy()
    out = simulate_rule(ex, np.asarray(g, np.int8), seg_start, k, hold, 0, 0)
    return np.array_equal(out, np.asarray(p, np.int8))


# ------------------------------------------------------------------ runs of U windows
def u_runs(g, win_cell, win=300):
    """Maximal runs of consecutive U windows in one segment: list of dicts (a, b frame range, seg_start, gprev,
    gnext, event_after)."""
    n = len(g)
    isU = np.array([c == "U" for c in win_cell])
    out = []
    i = 0
    nw = len(win_cell)
    cg = np.cumsum(g[::-1])[::-1]          # event frames from t to the end
    while i < nw:
        if not isU[i]:
            i += 1
            continue
        j = i
        while j + 1 < nw and isU[j + 1]:
            j += 1
        a, b = i * win, min((j + 1) * win, n)
        out.append(dict(a=a, b=b, seg_start=a == 0, gprev=int(g[a - 1]) if a > 0 else 0,
                        gnext=int(g[b]) if b < n else 0, event_after=bool(b < n and cg[b] > 0)))
        i = j + 1
    return out


def run_extreme(g_run, r, k, hold, obj, sense, tpar=0.0):
    v, _ = dp_run(np.asarray(g_run, np.int8), r["gprev"], r["gnext"], r["event_after"], r["seg_start"],
                  k, hold, obj, tpar, sense, False)
    return v


def ratio_extreme(a, b, runs, k, hold, sense, iters=60):
    """LEGACY (run-local relaxation). Extreme of (a + sum TP_r) / (b + sum P_r): sense = +1 max, -1 min.
    runs: list of (g_run, r). Bisection on t for phi(t) = opt_p [a - t b + sum (TP - t P)] = 0."""
    def phi(t):
        tot = a - t * b
        for g_run, r in runs:
            tot += run_extreme(g_run, r, k, hold, 4, sense, t)
        return tot
    # opt ratio >= t  iff  phi(t) >= 0 (phi decreasing in t because the denominator is positive)
    if phi(1.0) >= 0:
        return 1.0
    if phi(0.0) < 0:
        return np.nan
    lo, hi = 0.0, 1.0
    for _ in range(iters):
        mid = 0.5 * (lo + hi)
        if phi(mid) >= 0:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)
