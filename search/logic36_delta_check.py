"""3,6/5：logic36_delta.py（48 世代前と違う所だけの計算）を、logic36_cluster.py の Board と、全部のセルで比べる。
usage: python -X utf8 logic36_delta_check.py random 種 秒                       無作為な盤面と取り除く範囲。周期と、取り除く間隔も変える
       python -X utf8 logic36_delta_check.py cells 形1.npz 形2.npz              途中の形どうし（時刻、全部のセル、数の移りかわり）
       python -X utf8 logic36_delta_check.py digest 形.npz…                    全部のセルの指紋（logic36_delta.py の記録に出るものと同じ計算）
       python -X utf8 logic36_delta_check.py agree DIR 置き方 はじめの数,… コマの数 形.npz   速い照合が、もとの照合と同じ答えか（わざと壊した盤面でも）"""
import sys
import time

import numpy as np

from logic36_cluster import Board
from logic36_delta import Delta, compare_fast, digest
from logic36_whole import cull

order = lambda c: c[np.lexsort(c.T)]


def same(a, b):
    a, b = order(a), order(b); return a.shape == b.shape and bool((a == b).all())


def random_boards(seed, sec, least=0):
    t, k, n, w, z = time.time(), 0, 0, 0, 0
    while time.time() - t < sec or k < least:
        r = np.random.default_rng([seed, k]); k += 1; L = int(r.integers(40, 200)); c = []
        for _ in range(int(r.integers(5, 60))):
            s = int(r.integers(3, 9)); c.append(np.argwhere(r.random((s,) * 3) < r.uniform(.1, .5)) + r.integers(0, L, 3))
        c = np.unique(np.concatenate(c), axis=0); a, b = Board(), Board(); a.add(c); b.add(c); m = int(r.integers(1, 30)); ax = r.integers(0, 3, m); T = np.array([(x, *[i for i in range(3) if i != x], 1, *r.integers(-5, L, 3), *sorted(r.integers(-9, L, 2).tolist())) for x in ax.tolist()], np.int64); W = [(*(v := r.integers(-5, L, 3)).tolist(), *(v + r.integers(5, 40, 3)).tolist())]; ev = int(r.choice([1, 3, 7, 100])); d = Delta(b, (T, W), int(r.choice([4, 4, 8, 48])))
        while a.t < d.t:
            a.step()
        for i in range(30):
            assert a.t == d.t and same(a.cells(), d.cells()), (seed, k, a.t); n += 1; a.step(); d.step()
            if i % ev == 0:
                z += cull(a, (T, W)); d.cull()
        w += d.work
    print("無作為な盤面", k, "比べた回数", n, "計算し直した塊", w, "取り除いた塊", z, "★ 全部のセルが一致"); return n


if __name__ == "__main__":
    if sys.argv[1] == "random":
        random_boards(int(sys.argv[2]), float(sys.argv[3]))
    elif sys.argv[1] == "digest":
        for f in sys.argv[2:]:
            x = np.load(f); print(f, "時刻", int(x["t"]), "セル", len(x["c"]), "指紋", digest(x["c"]), flush=True)
    elif sys.argv[1] == "cells":
        x, y = (np.load(f) for f in sys.argv[2:4]); assert int(x["t"]) == int(y["t"]), (int(x["t"]), int(y["t"])); u, v = x["c"], y["c"]; print("時刻", int(x["t"]), "セル", len(u), len(v), "★ 全部のセルが一致" if same(u, v) else "違う", "数の移りかわり", x["ht"].tolist() == y["ht"].tolist() and x["hc"].tolist() == y["hc"].tolist())
    else:
        import logic36_r110 as R
        from logic36_compare import compare
        from logic36_layout_proof import check
        from logic36_logic import read_layout
        o, p, n0, F, f = sys.argv[2], sys.argv[3], [int(x) for x in sys.argv[4].split(",")], int(sys.argv[5]), sys.argv[6]; R.init(o); D = read_layout(p); G = check(o, D)[2]; z = np.load(f); T, c = int(z["t"]), z["c"].astype(np.int64)
        for q in (0, .02):                                                  # q：でたらめに消すセルの割合
            e = c[np.random.default_rng(1).random(len(c)) >= q]; a, b = compare(o, D, n0, F, T, e, G), compare_fast(o, D, n0, F, T, e, G); print("消した割合", q, "比べた宇宙船", a[1], "食い違い", sum(map(len, a[0].values())), "★ 2 つの照合が同じ" if a == b else "違う", flush=True)
