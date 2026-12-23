"""3,6/5：logic36_whole.py の途中の形から、何も取り除かずに 800 世代進めて、止まった合図の列 Z0 の、最後の衝突の先に宇宙船がいるかを見る。
usage: python -X utf8 logic36_halt.py DIR 置き方 はじめの数,… コマの数 形(.npy ははじめの形、.npz は途中の形)…"""
import sys

import numpy as np

import logic36_r110 as R
from logic36 import GP, P
from logic36_cluster import Board
from logic36_layout_proof import settle
from logic36_logic import read_layout, simulate
from logic36_whole import at


if __name__ == "__main__":
    o, p, n0, F = sys.argv[1], sys.argv[2], [int(x) for x in sys.argv[3].split(",")], int(sys.argv[4]); R.init(o); D = settle(read_layout(p)); l = D["L"]["Z0"]; k = max(a[3] for a in D["kill"] if a[2] == "Z0"); N = D["N"]
    T0 = int(min(D["L"][c][1] + P * kb + GP * m for a, ka, c, kb, m in D["kill"] if a == "START")) - 800      # はじめの形の時刻（logic36_whole.py と同じ）
    for f in sys.argv[5:]:
        b = Board()
        if f.endswith("npy"):
            b.t = T0; b.add(np.load(f))
        else:
            z = np.load(f); b.t = int(z["t"]); b.add(z["c"].astype(np.int64)); print("数の移りかわり", [(int(a), v.tolist()) for a, v in zip(z["ht"], z["hc"])])
        t0 = b.t
        while b.t < t0 + 800:
            b.step()
        has = set(map(tuple, b.cells().tolist())); on = lambda s: all(tuple(v) in has for v in at(l, s, b.t).tolist()); ix, S, al = simulate(D, n0, F, b.t)
        s = [q for q in range(-3 * N, N * F) if k + 4 < (b.t - l[1] - GP * q) / P < k + 40]; pred = {int(S[j]): bool(al[ix["Z0"], j]) for j in range(len(S))}
        print("時刻", b.t, "コマ", s[0] // N, "見た枠", len(s), "いる宇宙船", sum(map(on, s)), "論理の予想と", "★ 一致" if all(on(q) == pred[q] for q in s if q in pred) else "違う", flush=True)
