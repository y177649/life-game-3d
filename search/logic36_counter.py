"""3,6/5 のカウンター：静物の位置（15 マスで 1）で数を表し、+z へ飛ぶ宇宙船を続けて当てて +1・-1 する。
宇宙船は 20 世代で 15 マス進むので、静物が 15 マスの倍数だけ離れていても当たり方は同じになる（1 か所で確かめれば、どの数でも成り立つ）。
0 の判定：x か y の向きの宇宙船を位置 0 の静物に当てる。静物があれば食べられ（静物は戻る）、なければ通り抜ける。

usage: python logic36_counter.py DIR      （DIR に push.json と eaters.json）
"""
import collections
import json
import os
import sys

import numpy as np

from logic36 import D, P, X, Z, key, orients, rolls, stepk

ship = rolls(Z)[0]
V = lambda *a: np.array(a, np.int64)
kk = lambda c: np.sort(key(np.asarray(c, np.int64)))


def settle(c, want, tmax=160):
    k, w = kk(c), kk(want)
    for t in range(1, tmax + 1):
        k = stepk(k)
        if len(k) == len(w) and np.array_equal(k, w):
            return t
    return None


def seqs(moves, goal, depth=8, lim=40, width=400000):
    """動きの和が goal になる、いちばん短い並び（両側から探す）"""
    ms = list(moves); F = [{(0, 0, 0): ()}]
    for _ in range(depth // 2):
        nx = {}
        for p, s in F[-1].items():
            for m in ms:
                q = (p[0] + m[0], p[1] + m[1], p[2] + m[2])
                if max(abs(q[0]), abs(q[1])) <= 16 and abs(q[2]) <= lim and q not in nx and not any(q in f for f in F):
                    nx[q] = s + (m,)
            if len(nx) > width:
                break
        F.append(nx)
    best = None
    for i, f in enumerate(F):
        for j, g in enumerate(F[:i + 1]):
            if best and i + j >= len(best):
                continue
            for p, s in f.items():
                r = g.get((goal[0] - p[0], goal[1] - p[1], goal[2] - p[2]))
                if r is not None and (best is None or len(s) + len(r) < len(best)):
                    best = s + r
    return best


def main():
    o = sys.argv[1]; push = json.load(open(os.path.join(o, "push.json"))); eat = json.load(open(os.path.join(o, "eaters.json")))
    by = collections.defaultdict(dict)
    for r in push:
        by[json.dumps(r["cells"])].setdefault(tuple(r["move"]), r["ship"])
    best = None
    for ob, mv in by.items():
        up, dn = seqs(mv, (0, 0, D)), seqs(mv, (0, 0, -D))
        if up and dn and (best is None or len(up) + len(dn) < len(best[1]) + len(best[2])):
            best = (ob, up, dn)
        print(len(json.loads(ob)), "セル、動き", len(mv), "種類: +1", up and len(up), "-1", dn and len(dn), flush=True)
    if not best:
        print("±15 になる並びがない"); return
    ob, up, dn = best; c = V(*json.loads(ob)); mv = by[ob]
    print("使う静物", c.tolist(), "\n +1:", up, "\n -1:", dn)

    def lanes(seq):
        """並びの各回の宇宙船の列：静物が数 0 のときの基準位置（位相 0、z は 15 で割った余りだけが意味を持つ）"""
        out, at = [], V(0, 0, 0)
        for m in seq:
            out.append(V(*mv[m]) + at); at = at + V(*m)
        return out
    U, N = lanes(up), lanes(dn)
    # 連続運転：数が n のとき、固定した列から（ずっと手前から）撃つ
    n, pos, log = 0, c, []
    GAP = 144
    for op in "+++++--+---++--":
        L = U if op == "+" else N; n += 1 if op == "+" else -1
        cells, t = [pos], None
        z0 = -15 * 8 + min(int(l[2]) for l in L) // 15 * 15
        far = []
        for i, l in enumerate(L):
            q = l.copy(); q[2] = l[2] % 15 - 15 * 10 - 108 * i          # 144 世代（108 マス）おき。位相をそろえて置く
            ph = (-GAP * i) % P; q2 = q.copy(); q2[2] = l[2] % 15 - 150 + ((-GAP * i) // P) * D
            far.append(ship.frames[ph] + q2)
        k = kk(np.concatenate(cells + far)); w = kk(c + [0, 0, 15 * n]); t = 0; T = GAP * len(L) + 20 * (14 + n) + 60
        for t in range(T):
            k = stepk(k)
        ok = np.array_equal(k, w); log.append((op, n, ok)); pos = c + [0, 0, 15 * n]
        if not ok:
            break
    print("連続運転", "".join(x[0] for x in log), "→ 数", [x[1] for x in log], "すべて正しい" if all(x[2] for x in log) else "NG", flush=True)
    # 0 の判定
    tests = []
    for m in orients():
        d = m @ V(*Z)
        if d[2] != 0:
            continue
        oz = (ship.frames[0] @ m.T)
        for e in eat:
            if len(e["cells"]) != len(c):
                continue
            b = V(*e["cells"]) @ m.T
            if not np.array_equal(kk(b - b.min(0)), kk(c - c.min(0))):
                continue
            s = oz + m @ V(*e["ship"]) - b.min(0) + c.min(0)
            hit = settle(np.concatenate([c, s]), c)
            if hit is None:
                continue
            free = True
            for nn in (1, 2):                                               # 静物が位置 1, 2 なら通り抜けるか（3 以上は離れるので同じ）
                cc = c + [0, 0, 15 * nn]; k = kk(np.concatenate([cc, s]))
                for _ in range(100):
                    k = stepk(k)
                free &= np.array_equal(k, kk(np.concatenate([cc, s + 75 * d])))
            if free:
                tests.append((hit, d.tolist(), s.tolist()))
    tests.sort(key=lambda x: x[0]); print("0 の判定に使える当て方", len(tests), "最短", tests[0][:2] if tests else None)
    json.dump({"object": c.tolist(), "plus": [l.tolist() for l in U], "minus": [l.tolist() for l in N], "zero": tests[:20], "run": log},
              open(os.path.join(o, "counter.json"), "w"))


if __name__ == "__main__":
    main()
