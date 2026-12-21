"""壁まで何かが出ていった種（gunsearch_gpu.py --track の escapes.jsonl）を調べ、出ていった宇宙船の種類を数える。

種を端のない空間で動かし、本体から離れていく塊のうち「同じ形で進み続ける」ものを宇宙船として記録する。
向き（48 通り）と位相によらない目印でまとめ、ルールごとに種類と出た回数を出す。
グライダーをよく出すルールほど、自然にできる銃（周期的にグライダーを出す形）が見つかりやすいと考えられる。

usage:
  python escapes.py ESCAPES.jsonl [...] --out OUT.json [--steps 300] [--workers 3] [--limit 40]
"""
import argparse
import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import satparts as P            # noqa: E402
from objlib import canon        # noqa: E402


def ships_of(rec, steps=300, far=6):
    """種を動かし、本体から far 以上離れて進み続ける塊（宇宙船）の一覧を返す"""
    S, B = P.parse(rec["rule"])
    s = set(map(tuple, rec["cells"]))
    c0 = [sum(c[a] for c in s) / len(s) for a in range(3)]
    for _ in range(steps):
        s = P.life(s, S, B)
        if not s or len(s) > 20000:
            break
    out = []
    for grp in P.clusters(s):
        cen = [sum(c[a] for c in grp) / len(grp) for a in range(3)]
        if max(abs(cen[a] - c0[a]) for a in range(3)) < far:
            continue
        m = P.motion(grp, S, B, pmax=64)
        if not m:
            continue
        for grp, (p, d) in split_fleet(grp, m, S, B):
            ph = [frozenset(grp)]
            for _ in range(p - 1):
                ph.append(frozenset(P.life(ph[-1], S, B)))
            out.append({"period": p, "move": sorted(abs(v) for v in d), "cells": len(grp), "key": canon(ph),
                        "example": sorted(grp)})
    return rec["rule"], out


def split_fleet(grp, m, S, B):
    """並んで進む宇宙船の群れ（それぞれが単独でも同じ速さで進む）を、1 つずつの宇宙船に分ける。
    塊を距離 1 でつながる部分に分け、どの部分も単独で同じ速さ（移動/周期）で進むなら群れとみなす"""
    subs = P.clusters(grp, 1)
    if len(subs) > 1:
        v = tuple(x / m[0] for x in m[1])
        ms = [P.motion(set(g), S, B, pmax=64) for g in subs]
        if all(x and tuple(y / x[0] for y in x[1]) == v for x in ms):
            return [(set(g), x) for g, x in zip(subs, ms)]
    return [(grp, m)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("esc", nargs="+")
    ap.add_argument("--out", required=True)
    ap.add_argument("--steps", type=int, default=300)
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--limit", type=int, default=0, help="ルールごとに調べる種の数の上限")
    a = ap.parse_args()
    recs, used = [], {}
    for path in a.esc:
        for line in open(path, encoding="utf-8"):
            r = json.loads(line)
            if a.limit and used.get(r["rule"], 0) >= a.limit:
                continue
            used[r["rule"]] = used.get(r["rule"], 0) + 1
            recs.append(r)
    with ProcessPoolExecutor(max_workers=a.workers) as pool:
        res = list(pool.map(ships_of, recs, [a.steps] * len(recs), chunksize=4))
    table = {}
    nrec = {}
    for rule, ships in res:
        nrec[rule] = nrec.get(rule, 0) + 1
        d = table.setdefault(rule, {})
        for sh in ships:
            k = str(sh["key"])
            if k not in d:
                d[k] = {"period": sh["period"], "move": sh["move"], "cells": sh["cells"], "count": 0, "example": sh["example"]}
            d[k]["count"] += 1
    out = {rule: {"soups": nrec[rule], "ships": sorted(d.values(), key=lambda v: -v["count"])} for rule, d in table.items()}
    json.dump(out, open(a.out, "w", encoding="utf-8"), ensure_ascii=False)
    for rule, v in out.items():
        print(f"{rule}: 調べた種 {v['soups']}、宇宙船 {len(v['ships'])} 種類")
        for sh in v["ships"][:8]:
            print(f"  周期 {sh['period']:3d}  移動 {sh['move']}  {sh['cells']} セル  {sh['count']} 回")


if __name__ == "__main__":
    main()
