"""P1_FIX round 1 (proof check PC-1, PC-2), step A: count, on the stored footage records, the U runs whose boundary
couples them to the observed event indicator outside the run. EXPLORATORY; derived statistics only, no new measurement.

For every maximal run [a, b) of consecutive unsupported windows of a segment (registered pooling rule v2, definition b'):
  PC-1 (hold, P3):   g = 1 on the frame before the run; j = number of consecutive event frames ending at a - 1.
                     Classes: the event reaches the segment start; j >= 16; j <= 15.
  residual hold:     g = 0 on the frame before the run, but the last event frame lies d <= HOLD - 1 frames before a.
  PC-2 (backstop, P2-P4, event recall): an event whose first frame lies in the run continues past b; total length
                     l (to its end in the segment), j_in = frames inside the run. Classes: l >= 16 (of which
                     j_in <= 15: the run-local programme could leave it uncaught); l <= 15.
Output: results/corrected/r2_boundary_counts.json
"""
from __future__ import annotations
import os
os.environ["NINE_VARIANT"] = "corrected"
import json
from pathlib import Path

import numpy as np
import pandas as pd

import variant as V
from bounds_dp import u_runs
from strata import window_table
from r2_exploratory import cellmap, target_segments, KR, HOLD3

RES = V.RES


def classify(g, cells):
    n = len(g)
    rows = []
    for r in u_runs(g, cells):
        a, b = r["a"], r["b"]
        d = dict(n_runs=1, seg_start=int(a == 0), frames=b - a)
        # ---- entry
        d.update(pc1_gprev1=0, pc1_reaches_seg_start=0, pc1_j_ge16=0, pc1_j_le15=0, residual_hold=0)
        if a > 0 and g[a - 1] == 1:
            j = 0
            while a - 1 - j >= 0 and g[a - 1 - j] == 1:
                j += 1
            d["pc1_gprev1"] = 1
            if a - j == 0:
                d["pc1_reaches_seg_start"] = 1
            elif j > KR:
                d["pc1_j_ge16"] = 1
            else:
                d["pc1_j_le15"] = 1
        elif a > 0:
            dd = 0
            while a - 1 - dd >= 0 and g[a - 1 - dd] == 0:
                dd += 1
            if a - 1 - dd >= 0 and dd <= HOLD3 - 1:
                d["residual_hold"] = 1
        # ---- exit
        d.update(pc2_straddle=0, pc2_l_ge16=0, pc2_l_ge16_jin_le15=0, pc2_l_le15=0)
        if b < n and g[b - 1] == 1 and g[b] == 1:
            s = b - 1
            while s - 1 >= 0 and g[s - 1] == 1:
                s -= 1
            if s >= a:                                  # first frame inside the run: attributed to the run
                e = b
                while e < n and g[e] == 1:
                    e += 1
                ell, jin = e - s, b - s
                d["pc2_straddle"] = 1
                if ell > KR:
                    d["pc2_l_ge16"] = 1
                    d["pc2_l_ge16_jin_le15"] = int(jin <= KR)
                else:
                    d["pc2_l_le15"] = 1
        rows.append(d)
    return rows


def main():
    from transport import units
    cmap = cellmap()
    pre = json.loads(V.PRE_JSON.read_text(encoding="utf-8"))
    pdep = set(pre["design"]["pooling_dependent_blocks"])
    segs = target_segments()
    rows = []
    for s in segs:
        wt = window_table(s["g_bp"])
        cells = np.array([cmap.get(k, "U") for k in wt.key.values])
        for d in classify(np.asarray(s["g_bp"], np.int8), cells):
            rows.append(dict(d, block_id=s["block_id"], cam_tag=s["cam_tag"], session=s["session"], seg=s["seg"]))
    x = pd.DataFrame(rows)
    blk = pd.DataFrame([dict(block_id=s["block_id"], cam_tag=s["cam_tag"], session=s["session"]) for s in segs]
                       ).drop_duplicates("block_id")
    cols = [c for c in x.columns if c not in ("block_id", "cam_tag", "session", "seg")]
    out = {"note": "exploratory; U runs of the footage under the registered rule v2, definition b'; KR = 15, HOLD = 4",
           "n_segments": len(segs), "units": []}
    for u in units(blk, pdep):
        if u["level"] not in ("camera", "session", "all"):
            continue
        y = x[x.block_id.isin(u["blocks_all"])]
        out["units"].append(dict(level=u["level"], unit=str(u["unit"]), **{c: int(y[c].sum()) for c in cols}))
    (RES / "r2_boundary_counts.json").write_text(json.dumps(out, indent=1))
    print(pd.DataFrame(out["units"]).to_string(index=False))


if __name__ == "__main__":
    main()
