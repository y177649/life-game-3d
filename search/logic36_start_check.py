"""3,6/5：はじめの形（logic36_whole.py の start）が、1 つの「静かな世界」のその時刻の形になっているかを、マス単位で確かめる。
START が最初の衝突に届く 800 + g 世代前の形を作って g 世代進め、800 世代前の形をじかに作ったものと比べる。
start は、銃・衝突の途中・カウンター・飛んでいる宇宙船を別々に計算して重ねる。48 世代以上進めると、途中だった衝突は全部、盤面の上で本当に計算し直されるので、部品の途中の姿や重ね方に誤りがあれば、じかに作った形と食いちがう。
ただし、列の有無や型が論理式どおりかは見ない（両方の時刻で同じようにまちがえると、見つからない）。それは logic36_whole.py が、はじめの形を論理の予想と 1 隻ずつ照合して確かめる。
違ってよいのは、取り除いてよい宇宙船（いちばん先の衝突を過ぎたもの、銃が後ろへ撃ったもの）だけ。
残った違いが、どれも、ほかのセルから 3 マス以上離れた無傷の宇宙船 1 隻で、取り除いてよい所にあることを確かめる。それ以外の違いが 1 マスでもあれば不合格。
g は 48 の倍数にする。銃は、時刻を 48 で割った余りごとに、置き方を何通りかの中から 1 つ選ぶので、余りが違うと、芯と後ろ向きの列の違う銃になる（列へ撃つ宇宙船は同じ）。
usage: python -X utf8 logic36_start_check.py DIR 置き方 はじめの数,… g [g …]"""
import sys
import time

import numpy as np

import logic36_r110 as R
from logic36_compile import module
from logic36_logic import read_layout
from logic36_module_proof import EXIT
from logic36_layout_proof import settle
from logic36 import GP, P
from logic36_circuit import SH
from logic36_cluster import Board
from logic36_whole import cull, cull_table, start


def rows(c):
    c = np.ascontiguousarray(c.astype(np.int64)); return c.view([("", np.int64)] * 3).ravel()


def rest(d, c, D, G, ev, low):
    """盤面 c にだけあるセル d から、取り除いてよい宇宙船（無傷の 1 隻で、c のほかのセルから 3 マス以上離れ、銃の後ろを後ろ向きに飛ぶか、列のいちばん先の衝突を過ぎたもの）を除いた残り"""
    left = set(map(tuple, d.tolist())); every = set(map(tuple, c.tolist())); base = lambda n: n.split(".")[0]; n3 = [(x, y, z) for x in range(-2, 3) for y in range(-2, 3) for z in range(-2, 3)]
    for n, (e, t, q) in D["L"].items():
        if not left:
            break
        a = R.ax(e); sg = int(np.sum(e)); q = np.asarray(q); part = "." in n and n[0] in "LKAWT"; r = np.array(list(left)); u = np.delete(r - q, a, 1); r = r[((u >= -2) & (u <= 7)).all(1)]
        if not len(r):
            continue
        back = None if n == "START" else -180 if part and n[0] == "K" else 15 * low if part and n[0] == "L" else 15 * G[n]                     # 銃の場所。これより後ろ
        past = max([15 * k + 27 for k in ev[n]] + ([EXIT.get(base(n), EXIT["K"])] if part and n[0] != "L" else []), default=None)      # いちばん先の衝突の箱より先
        for v, ok in ((tuple(-x for x in e), lambda k: back is not None and k.max() < back), (tuple(e), lambda k: past is not None and k.min() > past)):
            for cell in map(tuple, r[np.argsort(r[:, a])].tolist()):        # 残っているセルのうち、軸の座標がいちばん小さいものから、それを端に持つ宇宙船を探す
                if cell in left:
                    for f in range(P):
                        y = SH[v].at(f) + np.where(np.arange(3) == a, 0, q); y[:, a] += cell[a] - y[:, a].min(); w = set(map(tuple, y.tolist()))
                        if cell in w and w <= every and w & left and ok((y[:, a] - q[a]) * sg) and not any((x + i, yy + j, z + k) in every and (x + i, yy + j, z + k) not in w for x, yy, z in w for i, j, k in n3):
                            left -= w; break
    return sorted(left)


if __name__ == "__main__":
    o, path, n0, gs = sys.argv[1], sys.argv[2], dict(enumerate(int(x) for x in sys.argv[3].split(","))), [int(x) for x in sys.argv[4:]]; R.init(o); low = min(module(o)[0].k.values()) - 14; assert all(g % GP == 0 for g in gs), "g は 48 の倍数"; D = settle(read_layout(path)); quiet = lambda *a, **k: None; t0 = time.time(); good = True
    b, T0, G, ev = start(o, D, n0, quiet); TW = cull_table(o, D, G, ev); x = b.cells(); print("じかに作った形", len(x), "セル", round(time.time() - t0), "秒", flush=True)
    for g in gs:
        e, T1, G1, _ = start(o, D, n0, quiet, 800 + g); assert T1 == T0 - g and G1 == G, "時刻か銃の場所が違う"; m = e.population()
        e.step() if g >= e.n else None
        while e.t + e.n <= T0:
            e.step()
            if (e.t - T1) % 400 < e.n and e.t < T0 - 20:                    # 宇宙船は 20 世代に 1 世代だけ、4 マスの粒が離れた塊になり、片方だけ取り除かれることがある（離れた粒は次の世代に消える）。比べる直前には取り除かない
                cull(e, TW)
        y = e.cells()
        if e.t < T0:                                                        # 残りは 1 世代ずつ進める盤面で
            f = Board(1); f.t = e.t; f.add(y)
            while f.t < T0:
                f.step()
            e = f
        y = e.cells(); p, q = rows(x), rows(y); d1, d2 = x[~np.isin(p, q)], y[~np.isin(q, p)]; r1, r2 = rest(d1, x, D, G, ev, low), rest(d2, y, D, G, ev, low); ok = not r1 and not r2; good &= ok
        print("世代", g, "前から：始め", m, "セル、進めた形", len(y), "セル。同じマス", int(np.isin(p, q).sum()), "、じかの形だけ", len(d1), "、進めた形だけ", len(d2), "、うち取り除いてよい宇宙船でないもの", len(r1) + len(r2), "★" if ok else ("違う", r1[:4], r2[:4]), round(time.time() - t0), "秒", flush=True)
    print("★ 合格" if good else "不合格")
