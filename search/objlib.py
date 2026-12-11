"""探索で出てきた種から、静物・振動子を1つずつ取り出して、部品の一覧（ライブラリ）を作る。

使い方:
  python objlib.py OSC.jsonl [OSC2.jsonl ...] --out OUT.json [--rules 4,5/5 5,7/6] [--workers 4] [--limit 300]

OSC.jsonl は gunsearch_gpu.py の oscillators.jsonl（周期 3 以上になった種の例）。
種を GPU と同じ箱（吸収壁）で落ち着くまで動かし、最後の状態を「互いに影響しない塊」に分け、
塊ごとに端のない空間で動かし直して周期を確かめる。向き（48 通り）と位相を区別しない目印で同じものをまとめる。
"""
import argparse
import itertools
import json
import os
import sys

import numpy as np
from scipy import ndimage

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import gunverify as V          # noqa: E402
import satparts as P           # noqa: E402

# 立方体の対称 48 通り（軸の並べ替え × 符号）
SYMS = [(perm, sg) for perm in itertools.permutations(range(3)) for sg in itertools.product((1, -1), repeat=3)]


def orient(cells, s):
    perm, sg = s
    return [tuple(sg[a] * c[perm[a]] for a in range(3)) for c in cells]


def key_of(cells):
    a, _ = P.norm(cells)
    return tuple(sorted(a))


def canon(phases):
    """位相と向きによらない目印（すべての位相・向きの中で最小のもの）"""
    best = None
    for f in phases:
        for s in SYMS:
            k = key_of(orient(f, s))
            if best is None or k < best:
                best = k
    return best


def period_free(cells, S, B, pmax):
    """端のない空間で、同じ場所に戻るまでの周期。戻らなければ None"""
    s0 = frozenset(cells); s = set(s0)
    for t in range(1, pmax + 1):
        s = P.life(s, S, B)
        if not s:
            return None
        if s == s0:
            return t
    return None


def components(state, tbl, p):
    """周期 p の状態を、すべての位相を合わせた足跡で「距離 3 以内でつながる塊」に分ける"""
    foot = state.astype(bool).copy(); c = state
    for _ in range(p - 1):
        c, _ = V.step(c, tbl)
        foot |= c.astype(bool)
    lab, n = ndimage.label(ndimage.binary_dilation(foot, np.ones((3, 3, 3))), np.ones((3, 3, 3)))
    out = []
    for k in range(1, n + 1):
        m = (lab == k) & state.astype(bool)
        cells = [tuple(map(int, v)) for v in np.argwhere(m)]
        if cells:
            out.append(cells)
    return out


def objects_from_soup(cells, rule, shape=(32, 32, 32), tmax=4096):
    """種を箱で落ち着かせ、出てきた静物・振動子を返す: [(周期, 位相0のセル, 位相ごとのセル)]"""
    tbl = V.rule_table(rule)
    S, B = P.parse(rule)
    c = np.zeros(shape, np.int8)
    a = np.array(cells)
    c[tuple(a.T)] = 1
    r = V.settle(c, tbl, tmax, 512)
    if r is None:
        return []
    p, kills, state, t = r
    if kills or not state.any():
        return []
    out = []
    for comp in components(state, tbl, p):
        q = period_free(comp, S, B, max(2 * p, 64))
        if q is None:
            continue                                   # 壁がないと形が保てない（壁に触れていた）
        ph = [frozenset(comp)]
        for _ in range(q - 1):
            ph.append(frozenset(P.life(ph[-1], S, B)))
        out.append((q, sorted(comp), ph))
    return out


def _soup_job(args):
    """1つの種から部品を取り出し、目印をつけて返す（別のプロセスで動かす）"""
    cells, rule = args
    return rule, [(q, comp, canon(ph), [len(f) for f in ph],
                   [max(c[a] for f in ph for c in f) - min(c[a] for f in ph for c in f) + 1 for a in range(3)])
                  for q, comp, ph in objects_from_soup(cells, rule)]


def build(osc_paths, rules=None, workers=1, limit=0):
    """oscillators.jsonl（いくつでも）から部品の一覧を作る。limit: ルール・周期ごとに使う種の数の上限（0 は全部）"""
    if isinstance(osc_paths, str):
        osc_paths = [osc_paths]
    jobs, used = [], {}
    for path in osc_paths:
        for line in open(path, encoding="utf-8"):
            r = json.loads(line)
            if rules and r["rule"] not in rules:
                continue
            k = (r["rule"], r.get("period"))
            if limit and used.get(k, 0) >= limit:
                continue
            used[k] = used.get(k, 0) + 1
            jobs.append((r["cells"], r["rule"]))
    lib = {}
    if workers > 1:
        from concurrent.futures import ProcessPoolExecutor
        with ProcessPoolExecutor(max_workers=workers) as pool:
            results = list(pool.map(_soup_job, jobs, chunksize=8))
    else:
        results = [_soup_job(j) for j in jobs]
    for rule, objs in results:
        d = lib.setdefault(rule, {})
        for q, comp, k, pops, ext in objs:
            if k not in d:
                d[k] = {"period": q, "cells": [list(c) for c in k], "pop_min": min(pops), "pop_max": max(pops),
                        "box": ext, "count": 0}
            d[k]["count"] += 1
    return {rule: sorted(d.values(), key=lambda o: (o["period"], o["pop_min"])) for rule, d in lib.items()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("osc", nargs="+", help="oscillators.jsonl（いくつでも）")
    ap.add_argument("--out", required=True)
    ap.add_argument("--rules", nargs="*")
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--limit", type=int, default=0, help="ルール・周期ごとに使う種の数の上限")
    a = ap.parse_args()
    lib = build(a.osc, a.rules, a.workers, a.limit)
    with open(a.out, "w", encoding="utf-8") as f:
        json.dump(lib, f, ensure_ascii=False)
    for rule, objs in lib.items():
        print(rule, len(objs), "種類")
        for o in objs:
            print(f"  周期 {o['period']:3d}  セル {o['pop_min']}〜{o['pop_max']}  大きさ {o['box']}  出た回数 {o['count']}")


if __name__ == "__main__":
    main()
