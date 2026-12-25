"""3,6/5：長い計算（logic36_events_long.py。使わない記録を捨てながら進める）の途中の盤面の全体を、素朴なセルの計算で 48 世代進めて、同じ計算の 48 世代後と比べる。
素朴な計算と指紋は logic36_u22_cells.py と同じもの（隣 26 マスを数えるだけ。1 辺 512 マスの区画に分け、まわり 48 マスを付ける）。違いは、はじめの形からではなく、保存した途中の形から始めることと、Windows でも動くように、子のプログラムではなくスレッドで分けること。
比べる 48 世代は、保存した形の先の 1 コマを 48 世代ごとに見て、変化のいちばん多い所を選ぶ。
usage: python -X utf8 logic36_events_cells.py DIR 置き方 途中の形.pkl 記録.json [スレッドの数] [壊す]"""
import json
import pickle
import sys
import time
from concurrent.futures import ThreadPoolExecutor

import numba as nb
import numpy as np

import fullspeed
import logic36_r110 as R
import logic36_u22_cells as U
from logic36 import GP
from logic36_layout_proof import check, settle
from logic36_logic import read_layout
from logic36_whole import cull_table

@nb.njit(nogil=True)
def blocks(rows, st, cnt, cells, bs, be, br, bx, lo, hi):
    """logic36_u22_cells.blocks と同じ計算。違いは、数える表を世代ごとに作り直さず、使った所だけ消して使い回すこと（作り直すと、メモリの取り直しでほとんどの時間がかかる）。
    区画 lo〜hi-1 を 48 世代進めて、(数, 和 1, 和 2, 入れたセルの数)"""
    BL, NG = U.BL, U.NG; n, a, b, t = 0, np.uint64(0), np.uint64(0), 0; M = 1 << 14; key = np.full(M, -1, np.int64); num = np.zeros(M, np.int16); used = np.empty(M, np.int64); live = np.empty(M, np.int64)
    for w in range(lo, hi):
        X, Y, Z = bx[w, 0] * BL, bx[w, 1] * BL, bx[w, 2] * BL; m = 0
        for q in range(bs[w], be[w]):
            m += cnt[rows[br[q], 0]]
        if m > len(live):
            live = np.empty(2 * m, np.int64)
        m = 0
        for q in range(bs[w], be[w]):
            r = br[q]; i = rows[r, 0]
            for k in range(st[i], st[i] + cnt[i]):
                x, y, z = cells[k, 0] + rows[r, 1] - X + NG, cells[k, 1] + rows[r, 2] - Y + NG, cells[k, 2] + rows[r, 3] - Z + NG
                if 0 <= x < BL + 2 * NG and 0 <= y < BL + 2 * NG and 0 <= z < BL + 2 * NG:
                    live[m] = ((x + 200) << 28) | ((y + 200) << 14) | (z + 200); m += 1
        t += m
        for g in range(NG):
            if len(key) < 40 * m + 64:                                      # 表は、いつも埋まる数（多くて 27 m）より大きい
                while M < 40 * m + 64:
                    M *= 2
                key = np.full(M, -1, np.int64); num = np.zeros(M, np.int16); used = np.empty(M, np.int64)
            u = 0; mask = M - 1
            for q in range(m):
                for dx in range(-1, 2):
                    for dy in range(-1, 2):
                        for dz in range(-1, 2):
                            k = live[q] + (dx << 28) + (dy << 14) + dz; h = ((k * 0x9E3779B97F4A7C1) >> 20) & mask
                            while key[h] != k and key[h] != -1:
                                h = (h + 1) & mask
                            if key[h] == -1:
                                key[h] = k; used[u] = h; u += 1
                            num[h] += 100 if dx == 0 and dy == 0 and dz == 0 else 1
            if u > len(live):
                live = np.empty(2 * u, np.int64)
            m = 0
            for q in range(u):
                h = used[q]; c = num[h]
                if c == 5 or c == 103 or c == 106:
                    live[m] = key[h]; m += 1
                key[h] = -1; num[h] = 0
        for q in range(m):
            k = live[q]; x, y, z = (k >> 28) - 200 - NG, ((k >> 14) & 16383) - 200 - NG, (k & 16383) - 200 - NG
            if 0 <= x < BL and 0 <= y < BL and 0 <= z < BL:
                n += 1; a += U.mix(x + X, y + Y, z + Z, 1); b += U.mix(x + X, y + Y, z + Z, 777)
    return n, a, b, t


if __name__ == "__main__":
    o, path, src, out = sys.argv[1:5]; NT = int(sys.argv[5]) if len(sys.argv) > 5 else 8; fullspeed.on(); t0 = time.time(); sec = lambda: round(time.time() - t0); R.init(o); D = settle(read_layout(path)); bad, _, G = check(o, D); assert not bad; ev = {n: [] for n in D["L"]}
    for a, ka, c, kb, m in D["kill"]:
        ev[a].append(ka); ev[c].append(kb)
    TW = cull_table(o, D, G, ev); S = pickle.load(open(src, "rb")); E, f = S["E"], S["f"]; s0, F = E.done, D["N"] * GP // E.n; w = E.work; W = []; print("途中の形 コマ", f, "世代", s0 * E.n, "捨てた記録", S["cut"], sec(), "秒", flush=True)
    for k in range(F // 12):
        E.run(s0 + 12 * (k + 1)); W.append(E.work - w); w = E.work
    k = int(np.argmax(W)); g = s0 + 12 * k; print("先の 1 コマの変化", sum(W), "いちばん多い 48 世代", W[k], "世代", g * E.n, sec(), "秒", flush=True)
    S = pickle.load(open(src, "rb")); E = S["E"]; E.run(g); jm = U.limits(E, TW); r0 = E.rows(jmax=jm); nl = len(E.lines); w0 = E.work; E.run(g + 12); jm = np.r_[jm + 12, U.limits(E, TW)[nl:]]; r1 = E.rows(jmax=jm); b = E.b; b.table()
    cells = np.concatenate([s.astype(np.int64) for s in b.shape]); st = np.cumsum(b.cnt) - b.cnt; want = tuple(int(v) for v in U.total(r1, st, b.cnt, cells)); have = U.total(r0, st, b.cnt, cells); assert E.work - w0 == W[k]
    if "壊す" in sys.argv:                                                  # 試験：1 隻だけ 1 マスずらして、違いが見つかるか
        r0 = r0.copy(); r0[len(r0) // 3, 1] += 1
    bx, bs, be, br = U.split(r0, b.size); A = (r0, st, b.cnt, cells, bs, be, br, bx); print("塊", len(r0), "セル", have[0], "区画", len(bx), sec(), "秒", flush=True); life = blocks; life(*A, 0, 1); z = np.random.default_rng(3).choice(len(bx), 60, replace=False)
    for i in z.tolist() + [int(np.argmax(be - bs))]:                        # 無作為な 60 区画と、いちばん混んだ区画で、元の計算（logic36_u22_cells.blocks）と同じか
        assert life(*A, i, i + 1) == U.blocks(*A, i, i + 1), "使い回す形の計算が、元と違う"
    print("61 区画で、元の素朴な計算と同じ", sec(), "秒", flush=True); c = np.linspace(0, len(bx), 241).astype(int); parts = []
    with ThreadPoolExecutor(NT) as p:
        for i, q in enumerate(p.map(lambda r: life(*A, *r), [(int(u), int(v)) for u, v in zip(c, c[1:]) if u < v])):
            parts.append(q)
            if i % 40 == 39:
                print("  区画の計算", i + 1, "/ 240", sec(), "秒", flush=True)
    got = (sum(int(q[0]) for q in parts), sum(int(q[1]) for q in parts) % (1 << 64), sum(int(q[2]) for q in parts) % (1 << 64)); hx = lambda v: [f"{x:016x}" for x in v[1:]]
    print("世代", g * E.n, "→", (g + 12) * E.n, "素朴な計算のセル", got[0], "速い計算のセル", want[0], "指紋", *hx(got), "★ 盤面の全体が一致" if got == want else f"★★ 違う {hx(want)}", sec(), "秒", flush=True)
    json.dump(dict(layout=path, start=S["n0"], frame=f, discarded=S["cut"], from_gen=g * E.n, to_gen=(g + 12) * E.n, cells_before=int(have[0]), cells_naive=got[0], cells_events=want[0], fingerprint_naive=hx(got), fingerprint_events=hx(want), changes=W[k], changes_in_frame=sum(W), blocks=len(bx), same=got == want, broken="壊す" in sys.argv), open(out, "w"))
