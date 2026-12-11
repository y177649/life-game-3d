"""探索結果をまとめる: 位相の統合・複合体の除外・既知リストとの照合"""
import json, sys, math
import numpy as np
from scipy import ndimage
import gsearch2 as g

# 文献で報告されている (周期, 1周期の移動距離)。None は距離が本文から読めないもの
KNOWN = {
    "4,5/5":   [(4, math.sqrt(2)), (4, 2), (2, 1)],               # 1987, 1994
    "5,6,7/6": [(4, math.sqrt(2)), (8, 2)],                       # 1987, 1990
    "5,6/5":   [(2, 1), (4, 3), (7, math.sqrt(2))],               # 1991, 1994
    "6,7,8/5": [(2, math.sqrt(2)), (2, math.sqrt(2)), (3, 1)],    # 1992
    "2,3/5": [(4, None)], "2,5/5": [(3, None)], "2,7/5": [(2, None)],
    "3,5/5": [(2, None)], "3,6/5": [(4, None)], "3,7/5": [(3, None)],
    "3,8/5": [(2, None), (4, None)], "4/5": [(4, None)],
    "4,7/5": [(5, None), (8, None)], "5,8/5": [(2, None)],
    "5,7/6": [(4, math.sqrt(2))], "8/5": [(2, None), (2, None)],
    "6,8/5": [(2, None)], "7,8/5": [(2, None)],                    # 2006（8/5 の周期2の船がそのまま動く）
}


def phases(pts, tbl, period):
    c = np.zeros((g.M,) * 3, np.int8); c[tuple((np.array(pts) + 8).T)] = 1
    o = np.zeros_like(c); bb = g.bbox(c); out = []
    for _ in range(period):
        q = np.argwhere(c); out.append(g.canon(q - q.min(0)))
        g.gen1(c, o, tbl, bb)
    return out


def parts(pts):
    """距離1（3×3×3）でつながる塊に分ける"""
    u = np.zeros((40, 40, 40), bool); u[tuple((np.array(pts) + 2).T)] = True
    lab, k = ndimage.label(u, np.ones((3, 3, 3), bool))
    return [np.argwhere(lab == i) for i in range(1, k + 1)]


def main(files):
    recs = [json.loads(l) for f in files for l in open(f, encoding="utf-8")]
    byrule = {}
    for r in recs:
        byrule.setdefault(r["rule"], []).append(r)
    for rule, rs in byrule.items():
        tbl = g.parse(rule)
        groups = []  # each: dict(phases=set, rec=..., count)
        for r in rs:
            ph = set(phases(r["pts"], tbl, r["period"]))
            for gr in groups:
                if gr["phases"] & ph:
                    gr["phases"] |= ph; gr["count"] += r["count"]; gr["cells"].add(r["cells"]); break
            else:
                groups.append({"phases": ph, "rec": r, "count": r["count"], "cells": {r["cells"]}})
        exps = max(r.get("experiments", 0) for r in rs)
        print(f"\n== {rule}  (experiments {exps})")
        for gr in sorted(groups, key=lambda x: (x["rec"]["period"], min(x["cells"]))):
            r = gr["rec"]; d = math.sqrt(sum(v * v for v in r["disp"]))
            sub = parts(r["pts"])
            composite = len(sub) > 1 and all(g.test_glider(p, tbl) for p in sub)
            known = [k for k in KNOWN.get(rule, []) if k[0] == r["period"] and (k[1] is None or abs(k[1] - d) < 1e-6)]
            tag = "複合（既知グライダーの並走）" if composite else ("既知と一致" if known else "★ 既知リストにない")
            print(f"  period {r['period']:2d}  dist {d:.3f}  cells {sorted(gr['cells'])}  seen {gr['count']:5d}  {tag}")


if __name__ == "__main__":
    main(sys.argv[1:])
