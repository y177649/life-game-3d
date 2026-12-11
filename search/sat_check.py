"""SAT で見つかった形を確かめる: 本当に動くか / 既知の宇宙船の組み合わせか / 既知リストにあるか
usage: python sat_check.py sat_results.jsonl [bentley ships.csv]"""
import csv
import json
import sys

import numpy as np
from scipy.ndimage import label

import gsearch2 as g

# Bays の論文（周期, 移動距離の2乗）
BAYS = {"4,5/5": {(4, 2), (4, 4), (2, 1)}, "5,6,7/6": {(4, 2), (8, 4)}, "5,6/5": {(2, 1), (4, 9), (7, 2)},
        "6,7,8/5": {(2, 2), (3, 1)}, "8/5": {(2, 2)}, "5,7/6": {(4, 2)}}
BAYS_P = {"2,3/5": {4}, "2,5/5": {3}, "2,7/5": {2}, "3,5/5": {2}, "3,6/5": {4}, "3,7/5": {3}, "3,8/5": {2, 4},
          "4/5": {4}, "4,7/5": {5, 8}, "5,8/5": {2}, "6,8/5": {2}, "7,8/5": {2}}


def step(c, T):
    s = sum(np.roll(np.roll(np.roll(c, i, 0), j, 1), k, 2) for i in (-1, 0, 1) for j in (-1, 0, 1) for k in (-1, 0, 1)) - c
    return T[2 * s + c]


def phases(pts, T, n):
    M = 48; c = np.zeros((M, M, M), np.int8); c[tuple((np.array(pts) + 18).T)] = 1; out = set()
    for _ in range(n):
        q = np.argwhere(c)
        if len(q) == 0:
            break
        out.add(g.canon(q - q.min(0))); c = step(c, T)
    return out


def composite(pts, T, p):
    """3x3x3 でつながった部分に分け、各部分が単独でも同じように動き、互いに影響しないなら「組み合わせ」"""
    M = 48; c = np.zeros((M, M, M), np.int8); c[tuple((np.array(pts) + 18).T)] = 1
    lab, n = label(c, structure=np.ones((3, 3, 3)))
    if n < 2:
        return False
    parts = [(lab == i + 1).astype(np.int8) for i in range(n)]
    w = c.copy()
    for _ in range(2 * p):
        w = step(w, T); parts = [step(q, T) for q in parts]
        if not np.array_equal(np.clip(sum(parts), 0, 1), w):
            return False
    return all(g.test_glider(np.argwhere(q), list(T)) for q in [(lab == i + 1).astype(np.int8) for i in range(n)])


def main():
    rows = [json.loads(l) for l in open(sys.argv[1], encoding="utf-8")]
    bent = {}
    if len(sys.argv) > 2:
        for r in csv.DictReader(open(sys.argv[2], encoding="utf-8")):
            if r["kind"] == "OT3D":
                bent[r["id"]] = (r["rule"][2:], json.loads(r["cells"]))
    seen = {}
    stats = {"SAT": 0, "UNSAT": 0, "TIMEOUT": 0, "UNKNOWN": 0}
    for d in rows:
        for r in d["results"]:
            stats[r["status"] if r["status"] in stats else "UNKNOWN"] += 1
            if r["status"] != "SAT":
                continue
            T = np.array(g.parse(d["rule"]), np.int8)
            res = g.test_glider(np.array(r["pts"]), list(T))
            if not res:
                print("!! 動かない解", d["rule"], d["p"], d["d"]); continue
            ph = frozenset(phases(r["pts"], T, res[0]))
            key = (d["rule"], ph)
            if key in seen:
                continue
            dist2 = sum(v * v for v in res[1])
            known = []
            if (res[0], dist2) in BAYS.get(d["rule"], set()):
                known.append("Bays（周期と距離が一致）")
            if res[0] in BAYS_P.get(d["rule"], set()):
                known.append("Bays 2006（周期が一致）")
            for sid, (brule, bpts) in bent.items():
                if ph & phases(bpts, T, res[0]):
                    known.append(f"Bentley {sid}")
            comp = composite(r["pts"], T, res[0])
            seen[key] = (d["rule"], res, len(r["pts"]), comp, known, r["pts"])
    print("状態ごとの件数:", stats)
    print(f"異なる宇宙船: {len(seen)}")
    for rule, res, n, comp, known, pts in sorted(seen.values(), key=lambda v: (v[0], v[1][0])):
        tag = "組み合わせ（既知の並走）" if comp else ("既知: " + ", ".join(known) if known else "★ 既知リストにない")
        print(f"  {rule:8s} 周期{res[0]} 移動{res[1]} {n}セル  {tag}")
        if not comp and not known:
            print("     座標:", pts)


if __name__ == "__main__":
    main()
