"""Dot 10 exploratory analyses (docs/EXPLORATORY_PLAN_09_R2.md, committed 4ad457e before any footage run).

EXPLORATORY: written after every registered result was seen. Nothing here changes a registered number.
Variant: corrected (NINE_VARIANT=corrected is forced).

  python code/r2_exploratory.py ops    derive tau6 (raw-cue threshold) and tau7 (normalised-cue threshold, no
                                       backstop) on the 121 benchmark clips -> results/corrected/r2_ops.json
  python code/r2_exploratory.py run    refuses to run unless r2_ops.json is committed; then
        C2  P5 (event-driven hysteresis, cue-blind), P6, P7 on benchmark and MEVA S8; H3-type evaluation
        C1  Theorem 3 bounds for P1-P7 on camera / session / all units: whole-segment programme
            bounds_dp.dp_segment (P1_FIX round 1); the run-local relaxation of Dot 10 (commit be47d7d) is kept
            in the columns L_runlocal / U_runlocal for the before / after comparison
        C3  per benchmark dataset: transport of the registered policies; census by dataset
        ->  results/corrected/r2_exploratory.json, r2_c1_bounds.csv, r2_c2_cells.csv, r2_c3_cells.csv
"""
from __future__ import annotations
import os
os.environ["NINE_VARIANT"] = "corrected"
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd

import variant as V
from policies import window_metrics, MCOLS, METRICS
from bounds_dp import simulate_rule, u_runs, run_extreme, ratio_extreme, segment_extreme, ratio_extreme_segments
from strata import window_table, events

REPO = Path(__file__).resolve().parents[1]
RES = V.RES
OPS = RES / "r2_ops.json"
K5, H5 = 10, 15                       # P5 parameters fixed in the plan
KR, HOLD3 = 15, 4
MET = list(METRICS)
SEED = 20261206


# ------------------------------------------------------------------ data
def bench_segments():
    from bench_units import load_segments
    segs = [s for s in load_segments() if s["main"]]
    cue = pd.read_parquet(V.CACHE / "bench_cue.parquet")
    cue = cue[cue.dataset != "VIRAT-P"]
    mads = {f"{d}/{v}": c.sort_values("frame").mad.values for (d, v), c in cue.groupby(["dataset", "video"])}
    for s in segs:
        s["mad"] = mads[s["uid"]]
        assert len(s["mad"]) == len(s["g"]["bprime"])
    return segs


def target_segments():
    from meva_frames import load_segments
    from cue import normalise
    segs = load_segments()
    for s in segs:
        s["dn"], s["fn"] = normalise(s["mad"], s["fpx"])
    return segs


def cellmap():
    sm = pd.read_csv(RES / "strata_map_benchmark.csv")
    sm = sm[(sm.definition == "bprime") & (sm.rule == "v2") & (sm.arm == "main")]
    return dict(zip(sm.key, sm.h))


# ------------------------------------------------------------------ added policies (plan C2)
def p5(g):
    """Event-driven hysteresis, cue-blind: every K5-th frame, plus H5 frames after a processed event frame.
    The periodic count restarts after every processed frame (incl. the forced segment start), so the 10 offsets
    of the plan coincide; the average over them is the single deterministic sequence."""
    g = np.asarray(g, np.int8)
    return simulate_rule(np.zeros(len(g), np.int8), g, True, K5 - 1, H5, 0, 0)


def p6(mad, g, tau):
    ex = (np.nan_to_num(np.asarray(mad, float), nan=np.inf) > tau).astype(np.int8)
    return simulate_rule(ex, np.asarray(g, np.int8), True, -1, 0, 0, 0)


def p7(dn, g, tau):
    ex = (np.nan_to_num(np.asarray(dn, float), nan=np.inf) > tau).astype(np.int8)
    return simulate_rule(ex, np.asarray(g, np.int8), True, -1, 0, 0, 0)


def ops():
    from bench_units import search_tau, pooled_recall
    segs = bench_segments()
    tau6, r6 = search_tau(segs, lambda s, t: p6(s["mad"], s["g"]["bprime"], t), 1e-3, 1e2)
    tau7, r7 = search_tau(segs, lambda s, t: p7(s["dn"], s["g"]["bprime"], t), 1e-3, 1e2)
    r5 = pooled_recall(segs, lambda s: p5(s["g"]["bprime"]))
    out = dict(plan="docs/EXPLORATORY_PLAN_09_R2.md (commit 4ad457e)", status="exploratory", target_event_recall=0.90,
               P5=dict(K=K5, H=H5, benchmark_event_recall=r5, note="cue-blind; no tuning"),
               P6=dict(tau=tau6, benchmark_event_recall=r6, cue="raw mad", backstop=None, hold=None),
               P7=dict(tau=tau7, benchmark_event_recall=r7, cue="normalised dn (median 1800)", backstop=None, hold=None),
               rule="bench_units.search_tau, log grid of 60 points on [1e-3, 1e2] + 25 bisection steps, 121 main clips, (b')")
    OPS.write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))


def git_clean(path: Path) -> bool:
    rel = str(path.relative_to(REPO)).replace("\\", "/")
    t = subprocess.run(["git", "-C", str(REPO), "ls-files", "--error-unmatch", rel], capture_output=True).returncode == 0
    c = subprocess.run(["git", "-C", str(REPO), "diff", "--quiet", "HEAD", "--", rel]).returncode == 0
    return t and c


# ------------------------------------------------------------------ window tables for any policy
def windows_for(segs, side, procs, cmap):
    """procs: name -> function(seg) -> list of processing arrays (averaged, like P1 phases)."""
    rows = []
    for s in segs:
        g = s["g"]["bprime"] if side == "B" else s["g_bp"]
        wt = window_table(g)
        base = dict(key=wt.key.values, n0=wt.n.values, w_start=wt.w_start.values)
        cell = np.array([cmap.get(k, "U") for k in wt.key.values])
        for name, fn in procs.items():
            ms = [window_metrics(p, g) for p in fn(s)]
            m = np.mean(ms, axis=0)
            d = pd.DataFrame(m, columns=MCOLS)
            d["policy"] = name
            d["cell"] = cell
            d["key"] = base["key"]
            d["win_idx"] = np.arange(len(wt))
            if side == "B":
                d["video_uid"] = s["uid"]
                d["dataset"] = s["dataset"]
            else:
                d["block_id"], d["cam_tag"], d["session"], d["seg"] = s["block_id"], s["cam_tag"], s["session"], s["seg"]
            rows.append(d)
    return pd.concat(rows, ignore_index=True)


# ------------------------------------------------------------------ transport evaluation (registered estimator)
def transport_eval(bw, tw, pdep, unit_levels=("camera", "session", "all")):
    """bw: benchmark window rows of ONE policy; tw: target window rows of the same policy.
    Registered estimators: naive = pooled benchmark (all windows); transport = sum_h F_T nu_B / sum_h F_T de_B
    over supported cells with F_T > 0; observed = transportable windows (cell != U, pooling-dependent excluded)."""
    from transport import units
    out = []
    bs = bw[bw.cell != "U"].groupby("cell")[MCOLS].sum()
    tot = bw[MCOLS].sum()
    blk = tw.drop_duplicates("block_id")[["block_id", "cam_tag", "session"]]
    for u in units(blk, pdep):
        if u["level"] not in unit_levels:
            continue
        x = tw[tw.block_id.isin(u["blocks"]) & (tw.cell != "U") & tw.cell.isin(bs.index)]
        F = x.groupby("cell").n.sum()
        for met, (num, den) in METRICS.items():
            naive = tot[num] / tot[den] if tot[den] > 0 else np.nan
            cells = [c for c in F.index if F[c] > 0 and c in bs.index]
            nu = np.array([bs.loc[c, num] / bs.loc[c, "n"] for c in cells])
            de = np.array([bs.loc[c, den] / bs.loc[c, "n"] for c in cells])
            Fv = np.array([F[c] for c in cells], float)
            trd = float(Fv @ de) if len(cells) else 0.0
            tr = float(Fv @ nu) / trd if trd > 0 else np.nan
            od = float(x[den].sum())
            obs = float(x[num].sum()) / od if od > 0 else np.nan
            en, et = naive - obs, tr - obs
            defined = np.isfinite(obs) and np.isfinite(tr) and np.isfinite(naive) and en != 0
            out.append(dict(level=u["level"], unit=u["unit"], metric=met, naive=naive, transport=tr, M_obs=obs,
                            err_naive=en, err_transport=et,
                            error_ratio=abs(et) / abs(en) if defined else np.nan,
                            cell_PASS=bool(abs(et) <= 0.5 * abs(en)) if defined else None))
    return pd.DataFrame(out)


def summarise(c, name):
    d = c[c.level.isin(["camera", "session"]) & c.cell_PASS.notna()]
    return dict(policy=name, n=int(len(d)), n_pass=int(d.cell_PASS.sum()),
                rate=float(d.cell_PASS.mean()) if len(d) else np.nan,
                median_ratio=float(d.error_ratio.median()) if len(d) else np.nan,
                median_abs_err_naive=float(d.err_naive.abs().median()) if len(d) else np.nan)


# ------------------------------------------------------------------ C1: Theorem 3 bounds
def supported_part(tw_unit, bsum, met, obs_supp=None):
    """(N_S, Q_S): observed supported sums, or the plug-in (A1'): processed / false opens / precision use
    F_T(h) nu_B(h), F_T(h) delta_B(h); recalls use the OBSERVED target denominators E_T(h) times r_B(h)."""
    if obs_supp is not None:
        return obs_supp
    num, den = METRICS[met]
    Ftab = tw_unit[tw_unit.cell != "U"].groupby("cell")[["n", "E", "n_ev"]].sum()
    NS = QS = 0.0
    for c, r in Ftab.iterrows():
        b = bsum.loc[c]
        if met in ("frame_recall", "event_recall"):
            obsden = r.E if met == "frame_recall" else r.n_ev
            if b[den] > 0:
                NS += obsden * b[num] / b[den]
            QS += obsden
        else:
            NS += r.n * b[num] / b["n"]
            QS += r.n * b[den] / b["n"]
    return NS, QS


def unit_runs(tw_unit, segs_by_seg):
    runs = []
    for key, x in tw_unit.groupby(["block_id", "seg"]):
        s = segs_by_seg[key]
        cells = x.sort_values("w_start").cell.values
        for r in u_runs(s["g_bp"], cells):
            runs.append((s["g_bp"][r["a"]:r["b"]], r))
    return runs


def unit_segs(tw_unit, segs_by_seg):
    """One (key, g, isU) per segment of the unit; isU flags its unsupported 300-frame windows."""
    out = []
    for key, x in tw_unit.groupby(["block_id", "seg"]):
        s = segs_by_seg[key]
        out.append((key, np.asarray(s["g_bp"], np.int8), np.asarray(x.sort_values("w_start").cell.values == "U")))
    return out


RULE = {"P2": (KR, 0), "P3": (KR, HOLD3), "P4": (KR, 0), "P6": (-1, 0), "P7": (-1, 0)}
OBJ = {"processed_frac": 0, "frame_recall": 1, "event_recall": 2, "false_open_per_frame": 3}
QCOL = {"processed_frac": "n", "false_open_per_frame": "n", "frame_recall": "E", "event_recall": "n_ev"}
_SEG = {}                 # (segment, k, hold, obj) -> (min, max); the U counts are additive over segments


def u_part(usegs, tw_unit, policy, met):
    """(min, max, Q_U) of the counts attributed to U windows over the decision sequences the rule can produce on
    the WHOLE segment (Theorem 3), for metrics with a policy-independent denominator."""
    k, hold = RULE[policy]
    obj = OBJ[met]
    mn = mx = 0.0
    for key, g, isU in usegs:
        if not isU.any():
            continue
        ck = (key, k, hold, obj)
        if ck not in _SEG:
            _SEG[ck] = (segment_extreme(g, isU, k, hold, obj, -1), segment_extreme(g, isU, k, hold, obj, +1))
        mn += _SEG[ck][0]
        mx += _SEG[ck][1]
    QU = float(tw_unit.loc[tw_unit.cell == "U", QCOL[met]].sum())
    return mn, mx, QU


def bounds_from(NS, QS, met, policy, usegs, upart=None, exact_U=None):
    if exact_U is not None:
        v = (NS + exact_U[0]) / (QS + exact_U[1]) if QS + exact_U[1] > 0 else np.nan
        return v, v
    if met == "precision":
        k, hold = RULE[policy]
        sg = [(g, u) for _, g, u in usegs if u.any()]
        return (ratio_extreme_segments(NS, QS, sg, k, hold, -1), ratio_extreme_segments(NS, QS, sg, k, hold, +1))
    mn, mx, QU = upart
    Q = QS + QU
    return ((NS + mn) / Q, (NS + mx) / Q) if Q > 0 else (np.nan, np.nan)


# run-local relaxation of Dot 10 (commit be47d7d): free entry state, free completion after the run. Kept unchanged
# so that the before / after table is recomputed, not copied.
def u_part_runlocal(runs, policy, met):
    k, hold = RULE[policy]
    obj = OBJ[met]
    mn = sum(run_extreme(gr, r, k, hold, obj, -1) for gr, r in runs)
    mx = sum(run_extreme(gr, r, k, hold, obj, +1) for gr, r in runs)
    QU = 0.0
    for gr, r in runs:
        if met in ("processed_frac", "false_open_per_frame"):
            QU += len(gr)
        elif met == "frame_recall":
            QU += float(np.sum(gr))
        else:
            st, _, _ = events(gr)
            QU += float(sum(1 for a in st if not (a == 0 and r["gprev"] == 1)))
    return mn, mx, QU


def bounds_runlocal(NS, QS, met, policy, runs, upart=None, exact_U=None):
    if exact_U is not None:
        v = (NS + exact_U[0]) / (QS + exact_U[1]) if QS + exact_U[1] > 0 else np.nan
        return v, v
    if met == "precision":
        k, hold = RULE[policy]
        return (ratio_extreme(NS, QS, runs, k, hold, -1, iters=40),
                ratio_extreme(NS, QS, runs, k, hold, +1, iters=40))
    mn, mx, QU = upart
    Q = QS + QU
    return ((NS + mn) / Q, (NS + mx) / Q) if Q > 0 else (np.nan, np.nan)


def run():
    if not OPS.exists() or not git_clean(OPS):
        sys.exit("r2_ops.json must exist and be committed before the footage run (plan C2).")
    op = json.loads(OPS.read_text())
    tau6, tau7 = op["P6"]["tau"], op["P7"]["tau"]
    cmap = cellmap()
    pre = json.loads(V.PRE_JSON.read_text(encoding="utf-8"))
    pdep = set(pre["design"]["pooling_dependent_blocks"])
    bsegs = bench_segments()
    tsegs = target_segments()
    new = {"P5": lambda s, side=None: [p5(s["g"]["bprime"] if "g" in s else s["g_bp"])],
           "P6": lambda s: [p6(s["mad"], s["g"]["bprime"] if "g" in s else s["g_bp"], tau6)],
           "P7": lambda s: [p7(s["dn"], s["g"]["bprime"] if "g" in s else s["g_bp"], tau7)]}
    bw_new = windows_for(bsegs, "B", new, cmap)
    tw_new = windows_for(tsegs, "T", new, cmap)
    # registered policies from the stored window tables
    bu = pd.read_parquet(RES / "benchmark_units.parquet")
    bu = bu[(bu.definition == "bprime") & bu.main]
    bu = bu.assign(cell=bu.h_v2_main, policy=[f"P1_K{k}" if p == "P1" else p for p, k in zip(bu.policy, bu.K)])
    reg = ["P1_K2", "P1_K5", "P1_K10", "P1_K30", "P2", "P3", "P4"]
    bu = bu[bu.policy.isin(reg)]
    mu = pd.read_parquet(RES / "meva_units.parquet")
    mu = mu.assign(policy=[f"P1_K{k}" if p == "P1" else p for p, k in zip(mu.policy, mu.K)])
    mu = mu[mu.policy.isin(reg)]

    # ---- self-check: generic transport_eval reproduces the registered E3 values for P1-P4
    e3 = pd.read_csv(RES / "E3_transport_cells.csv")
    maxdiff = 0.0
    for pol in reg:
        c = transport_eval(bu[bu.policy == pol], mu[mu.policy == pol], pdep)
        m = c.merge(e3[e3.policy == pol], on=["level", "unit", "metric"], suffixes=("", "_reg"))
        for a in ("naive", "transport", "M_obs"):
            d = (m[a] - m[f"{a}_reg"]).abs()
            maxdiff = max(maxdiff, float(np.nanmax(d.values)) if len(d) else 0.0)
    print(f"self-check vs registered E3: max |diff| = {maxdiff:.2e}")
    assert maxdiff < 1e-5, maxdiff

    # ---- C2
    c2rows, c2sum = [], []
    for pol in reg:
        c = transport_eval(bu[bu.policy == pol], mu[mu.policy == pol], pdep).assign(policy=pol)
        c2rows.append(c)
    for pol in ("P5", "P6", "P7"):
        c = transport_eval(bw_new[bw_new.policy == pol], tw_new[tw_new.policy == pol], pdep).assign(policy=pol)
        c2rows.append(c)
    c2 = pd.concat(c2rows, ignore_index=True)
    # registered H3 exclusions applied to P1-P4 for comparability: deterministic P1 processed / frame recall,
    # expected failures P2/P3 x frame recall
    excl = (c2.policy.str.startswith("P1") & c2.metric.isin(["processed_frac", "frame_recall"])) | \
           (c2.policy.isin(["P2", "P3"]) & (c2.metric == "frame_recall"))
    c2["registered_exclusion"] = excl
    c2.to_csv(RES / "r2_c2_cells.csv", index=False, float_format="%.6g")
    groups = {"P1 (K=2,5,10,30)": reg[:4], "P2-P4": ["P2", "P3", "P4"], "P5": ["P5"], "P6": ["P6"], "P7": ["P7"]}
    for gname, pols in groups.items():
        x = c2[c2.policy.isin(pols) & ~c2.registered_exclusion]
        c2sum.append(summarise(x, gname))
    for pol in reg + ["P5", "P6", "P7"]:
        c2sum.append(summarise(c2[(c2.policy == pol) & ~c2.registered_exclusion], pol))
    allunit = c2[c2.level == "all"][["policy", "metric", "naive", "transport", "M_obs"]]

    # ---- C1 (Theorem 3 bounds)
    tw = pd.concat([pd.DataFrame(dict(block_id=s["block_id"], cam_tag=s["cam_tag"], session=s["session"], seg=s["seg"],
                                      **{k: v for k, v in window_table(s["g_bp"]).items() if k in ("w_start", "n", "key")}))
                    for s in tsegs], ignore_index=True)
    tw["cell"] = tw.key.map(lambda k: cmap.get(k, "U"))
    E, NEV = [], []
    for s in tsegs:
        g = s["g_bp"]
        nw = (len(g) + 299) // 300
        E.append(np.bincount(np.arange(len(g)) // 300, weights=g, minlength=nw))
        st, _, _ = events(g)
        NEV.append(np.bincount(st // 300, minlength=nw) if len(st) else np.zeros(nw))
    tw["E"], tw["n_ev"] = np.concatenate(E), np.concatenate(NEV)
    segs_by_seg = {(s["block_id"], s["seg"]): s for s in tsegs}
    from transport import units
    blk = tw.drop_duplicates("block_id")[["block_id", "cam_tag", "session"]]
    U = [u for u in units(blk, pdep) if u["level"] in ("camera", "session", "all")]
    allB = pd.concat([bu, bw_new], ignore_index=True)
    allT = pd.concat([mu.assign(seg=mu.seg), tw_new], ignore_index=True)
    c1 = []
    for u in U:
        twu = tw[tw.block_id.isin(u["blocks_all"])]
        runs = unit_runs(twu, segs_by_seg)
        usegs = unit_segs(twu, segs_by_seg)
        for pol in reg + ["P5", "P6", "P7"]:
            bsum = allB[(allB.policy == pol) & (allB.cell != "U")].groupby("cell")[MCOLS].sum()
            y = allT[(allT.policy == pol) & allT.block_id.isin(u["blocks_all"])]
            yU = y[y.cell == "U"]
            yS = y[y.cell != "U"]
            pb = pol.split("_")[0]
            for met, (num, den) in METRICS.items():
                full = float(y[num].sum() / y[den].sum()) if y[den].sum() > 0 else np.nan
                exact = (float(yU[num].sum()), float(yU[den].sum())) if (pb == "P1" or pb == "P5") else None
                up = u_part(usegs, twu, pb, met) if (exact is None and met != "precision") else None
                L, Ub = bounds_from(*supported_part(twu, bsum, met), met, pb, usegs, up, exact)
                Lo, Uo = bounds_from(*supported_part(twu, bsum, met, (float(yS[num].sum()), float(yS[den].sum()))),
                                     met, pb, usegs, up, exact)
                upr = u_part_runlocal(runs, pb, met) if (exact is None and met != "precision") else None
                Lr, Ur = bounds_runlocal(*supported_part(twu, bsum, met), met, pb, runs, upr, exact)
                if upr is not None:
                    assert abs(upr[2] - up[2]) < 1e-9, (pol, met, upr[2], up[2])     # same U denominators
                c1.append(dict(level=u["level"], unit=u["unit"], policy=pol, metric=met, M_full_obs=full,
                               L=L, U=Ub, width=Ub - L,
                               contains=bool(L - 1e-9 <= full <= Ub + 1e-9) if np.isfinite(full) and np.isfinite(L) else None,
                               oracle_L=Lo, oracle_U=Uo,
                               oracle_contains=bool(Lo - 1e-9 <= full <= Uo + 1e-9) if np.isfinite(full) and np.isfinite(Lo) else None,
                               L_runlocal=Lr, U_runlocal=Ur,
                               omega=float(twu.n[twu.cell == "U"].sum() / twu.n.sum())))
        print("C1 unit done", u["level"], u["unit"], flush=True)
    c1 = pd.DataFrame(c1)
    c1.to_csv(RES / "r2_c1_bounds.csv", index=False, float_format="%.6g")
    cs = c1[c1.level.isin(["camera", "session"])]
    c1_by_pm = cs.groupby(["policy", "metric"]).agg(median_width=("width", "median"),
                                                     containment=("contains", "mean")).reset_index()
    c1_by_p = cs.groupby("policy").agg(median_width=("width", "median"), containment=("contains", "mean")).reset_index()
    e4 = pd.read_csv(RES / "E4_bounds.csv")
    e4cs = e4[e4.level.isin(["camera", "session"])]
    reg_by_p = e4cs.groupby("policy").agg(reg_median_width=("plugin_width", "median"),
                                          reg_containment=("plugin_contains", "mean")).reset_index()

    # ---- C3 per dataset
    reg3 = e3[e3.role == "H3_denominator"][["level", "unit", "policy", "metric"]]
    c3rows, c3sum = [], []
    for ds in ("CDnet2014", "LASIESTA", "BMC"):
        uids = {s["uid"] for s in bsegs if s["dataset"] == ds}
        for pol in reg:
            b = bu[(bu.policy == pol) & bu.video_uid.isin(uids)]
            c = transport_eval(b, mu[mu.policy == pol], pdep).assign(policy=pol, dataset=ds)
            c3rows.append(c)
    c3 = pd.concat(c3rows, ignore_index=True).merge(reg3, on=["level", "unit", "policy", "metric"])
    c3.to_csv(RES / "r2_c3_cells.csv", index=False, float_format="%.6g")
    for ds in ("CDnet2014", "LASIESTA", "BMC"):
        for gname, pols in (("P1", reg[:4]), ("P2-P4", ["P2", "P3", "P4"])):
            x = c3[(c3.dataset == ds) & c3.policy.isin(pols)]
            s_ = summarise(x, gname)
            s_["dataset"] = ds
            c3sum.append(s_)
    # census by dataset (raw strata keys, frame weighted, (b'))
    def prof(keys_n):
        f = keys_n.groupby("key").n.sum()
        return f / f.sum()
    bk = []
    for s in bsegs:
        wt = window_table(s["g"]["bprime"])
        bk.append(wt.assign(dataset=s["dataset"], uid=s["uid"], L=len(s["g"]["bprime"])))
    bk = pd.concat(bk, ignore_index=True)
    wT = prof(tw)
    census = {}
    for ds in ("ALL", "CDnet2014", "LASIESTA", "BMC"):
        x = bk if ds == "ALL" else bk[bk.dataset == ds]
        wB = prof(x)
        allk = wB.index.union(wT.index)
        tvv = 0.5 * float(np.abs(wB.reindex(allk, fill_value=0) - wT.reindex(allk, fill_value=0)).sum())
        unk = float(x.n[x.R.str.startswith("cens")].sum() / x.n.sum())
        late = float(x.n[x.w_start >= 1800].sum() / x.n.sum())
        clips = x.drop_duplicates("uid")
        census[ds] = dict(TV_bprime=tvv, share_unknown_recency=unk, share_frames_window_start_ge_1800=late,
                          n_clips=int(len(clips)), n_clips_ge_2101=int((clips.L >= 2101).sum()),
                          mean_clip_frames=float(clips.L.mean()))
    # rule 3 of P1_FIX: the whole-segment bounds lie inside the run-local ones of be47d7d, cell by cell
    tol = 1e-7
    wider = c1[(c1.L < c1.L_runlocal - tol) | (c1.U > c1.U_runlocal + tol)]
    changed = c1[((c1.L - c1.L_runlocal).abs() > tol) | ((c1.U - c1.U_runlocal).abs() > tol)]
    print(f"C1: {len(c1)} cells, {len(changed)} changed vs the run-local relaxation, {len(wider)} wider (must be 0), "
          f"oracle violations {int((c1.oracle_contains == False).sum())}")  # noqa: E712
    out = dict(status="exploratory (after the registered results were seen)", plan_commit="4ad457e",
               ops=op, selfcheck_max_diff_vs_E3=maxdiff,
               C2=dict(summary=c2sum, all_unit=allunit.round(6).to_dict("records")),
               C1=dict(by_policy=c1_by_p.merge(reg_by_p, on="policy", how="left").to_dict("records"),
                       by_policy_metric=c1_by_pm.to_dict("records"),
                       containment_overall=float(cs.contains.mean()),
                       containment_P1=float(cs[cs.policy.str.startswith("P1")].contains.mean()),
                       containment_P2P4=float(cs[cs.policy.isin(["P2", "P3", "P4"])].contains.mean()),
                       oracle_violations=int((c1.oracle_contains == False).sum()),  # noqa: E712
                       n_cells=int(len(cs)),
                       programme="whole-segment (bounds_dp.dp_segment), P1_FIX round 1",
                       cells_changed_vs_runlocal=int(len(changed)), cells_wider_than_runlocal=int(len(wider))),
               C3=dict(summary=c3sum, census=census))
    (RES / "r2_exploratory.json").write_text(json.dumps(out, indent=1, default=lambda o: None if (isinstance(o, float) and not np.isfinite(o)) else (float(o) if isinstance(o, (np.floating, np.integer)) else str(o))))
    print(json.dumps(dict(C2=c2sum, C1_by_policy=out["C1"]["by_policy"], C3=c3sum, census=census), indent=1, default=float))


def census():
    """A5: which part of the census follows from clip length. Adds C3.census_construction to r2_exploratory.json."""
    bsegs = bench_segments()
    rows = []
    for s in bsegs:
        g = s["g"]["bprime"]
        wt = window_table(g)
        rows.append(wt.assign(dataset=s["dataset"], uid=s["uid"], L=len(g)))
    bk = pd.concat(rows, ignore_index=True)
    out = {}
    for ds in ("ALL", "CDnet2014", "LASIESTA", "BMC"):
        x = bk if ds == "ALL" else bk[bk.dataset == ds]
        clips = x.drop_duplicates("uid")
        known_long = x.R.isin(["1800-18k", "gt18k"])
        cens_long = x.R.isin(["cens>=1800-18k", "cens>=gt18k"])
        out[ds] = dict(n_clips=int(len(clips)), max_clip_frames=int(clips.L.max()),
                       n_clips_ge_1801=int((clips.L >= 1801).sum()), n_clips_ge_2101=int((clips.L >= 2101).sum()),
                       share_frames_in_windows_start_ge_1800=float(x.n[x.w_start >= 1800].sum() / x.n.sum()),
                       share_frames_in_windows_start_ge_2100=float(x.n[x.w_start >= 2100].sum() / x.n.sum()),
                       share_frames_R_known_ge_1800=float(x.n[known_long].sum() / x.n.sum()),
                       share_frames_R_cens_ge_1800=float(x.n[cens_long].sum() / x.n.sum()),
                       share_frames_in_clips_shorter_than_2101=float(x.n[x.L < 2101].sum() / x.n.sum()))
    p = RES / "r2_exploratory.json"
    d = json.loads(p.read_text())
    d["C3"]["census_construction"] = out
    d["C3"]["census_construction_note"] = ("A window has known recency >= 1800 only if its start a >= 1801 + last event "
                                           "frame, i.e. a >= 2100 (window starts are multiples of 300): clips of at "
                                           "most 2100 frames cannot contain such a window. A censored label "
                                           ">= 1800 needs a >= 1800, i.e. at least 1801 frames.")
    p.write_text(json.dumps(d, indent=1))
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    {"ops": ops, "run": run, "census": census}[sys.argv[1]]()
