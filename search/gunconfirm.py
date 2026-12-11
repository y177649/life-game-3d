"""銃の候補を、端のない空間で動かして確かめる（壁の影響をなくした最後の確認）。

確かめること:
  1. 落ち着いたあと、中心の近く（芯）が周期 p でくり返すか（nper 周期ぶん）
  2. 全体のセルの数が 1 周期ごとに増え続け、増え方が加速しないか
     （宇宙船を同じ間隔で出し続けるなら、ほぼ一定の量ずつ増える。パファーなら増え方が速くなっていく）
  3. 芯の外のセルが動いているか（止まったものが伸びていくだけの「wick」を除く）
3 つとも満たせば ok。最後は Golly の 3D.lua で目で見て確かめる。

usage:
  python gunconfirm.py GUNS.jsonl [...] [--out OUT.jsonl] [--nper 4] [--workers 2]
"""
import argparse
import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import satparts as P  # noqa: E402


def confirm(cells, rule, period, settle=0, nper=4, radius=None, maxcells=60000):
    S, B = P.parse(rule)
    s = set(map(tuple, cells))

    def run(s, n):
        for _ in range(n):
            s = P.life(s, S, B)
            if not s or len(s) > maxcells:
                return s, False
        return s, True

    a = np.array(sorted(s))
    R = radius or max(24, int((a.max(0) - a.min(0)).max()) // 2 + 12)
    s, ok = run(s, settle + 2 * period + 64)
    if not ok:
        return {"ok": False, "why": "消えた" if not s else "大きくなりすぎた"}
    c = np.round(np.median(np.array(sorted(s)), 0))

    def core(s):
        a = np.array(sorted(s))
        return frozenset(map(tuple, a[np.abs(a - c).max(1) <= R]))

    cores, pops = [core(s)], [len(s)]
    for _ in range(nper):
        s, ok = run(s, period)
        if not ok:
            return {"ok": False, "why": "消えた" if not s else "大きくなりすぎた", "pops": pops}
        cores.append(core(s)); pops.append(len(s))
    periodic = all(x == cores[0] for x in cores[1:])
    growth = np.diff(pops).tolist()
    outer = set(s) - cores[-1]
    s2 = P.life(s, S, B)
    outer2 = set(s2) - core(s2)
    still = len(outer & outer2) / max(1, len(outer))
    grows = all(g > 0 for g in growth) and max(growth) <= 2.5 * max(1, min(growth))
    return {"ok": bool(periodic and grows and still < 0.9), "core_periodic": periodic, "growth": growth,
            "core_cells": len(cores[-1]), "outer_cells": len(outer), "outer_unchanged": round(still, 3), "radius": R}


def _job(rec):
    r = confirm(rec["cells"], rec["rule"], rec["period"], rec.get("settle_time", 0))
    return rec, r


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("guns", nargs="+")
    ap.add_argument("--out", default=None)
    ap.add_argument("--nper", type=int, default=4)
    ap.add_argument("--workers", type=int, default=2)
    a = ap.parse_args()
    recs = [json.loads(l) for p in a.guns for l in open(p, encoding="utf-8")]
    recs = [r for r in recs if r.get("period") and not r.get("long") and not r.get("wall")]
    with ProcessPoolExecutor(max_workers=a.workers) as pool:
        for rec, r in pool.map(_job, recs):
            print(f"{rec['rule']} 周期 {rec['period']}（{len(rec['cells'])} セル）: {'ok' if r['ok'] else 'だめ'} {r}", flush=True)
            if a.out:
                with open(a.out, "a", encoding="utf-8") as f:
                    f.write(json.dumps({**{k: v for k, v in rec.items() if k != 'cells'}, "confirm": r}, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    main()
