"""3,6/5：1+1 の機械を丸ごと動かしながら、動画のための記録を取る（計算は logic36_whole.py と同じ）。
usage: python -X utf8 logic36_whole_record.py DIR 置き方 はじめの数,… 終わりの世代 出力.npz [細かく取る始まり-終わり …]
記録：全体 = 384 世代（48 の倍数。列が全部埋まっていれば止まって見える）ごとの、塊の中心。カウンター = 指定した世代の間、4 世代ごとの、静物のまわりのセル"""
import sys
import time

import numpy as np

import logic36_r110 as R
from logic36_compile import module
from logic36_logic import read_layout
from logic36_whole import counts, cull, cull_table, start

if __name__ == "__main__":
    o, path, n0, T, out = sys.argv[1], sys.argv[2], [int(x) for x in sys.argv[3].split(",")], int(sys.argv[4]), sys.argv[5]; W = [tuple(map(int, x.split("-"))) for x in sys.argv[6:]]; R.init(o); D = read_layout(path); B = np.array(module(o)[0].D["block"], np.int64)
    b, T0, G, ev = start(o, D, dict(zip(sorted(D["regs"]), n0))); CT = cull_table(o, D, G, ev); base = [np.array(D["base"][r][0]) + B.min(0) for r in sorted(D["base"])]; F, C, N = [], [], []; t0 = time.time()
    while b.t <= T0 + T:
        g = b.t - T0
        if g % 400 < b.n:
            cull(b, CT); c = counts(b, D, B); N += [(g, *c)] if None not in c and (not N or list(N[-1][1:]) != c) else []
        if g % 384 < b.n:
            F.append(np.c_[np.full(len(b.id), g), b.pos + b.size[b.id] // 2].astype(np.int32))
        if any(x <= g <= y for x, y in W):
            for r, q in enumerate(base):
                p = b.pos - q; m = (np.abs(p + b.size[b.id] // 2) < [70, 70, 90]).all(1)
                if m.any():
                    c = b.cells(m) - q; c = c[(np.abs(c) <= [40, 40, 60]).all(1)]; C.append(np.c_[np.full(len(c), g), np.full(len(c), r), c].astype(np.int32))
        if g % 9600 < b.n:
            print(g, N, round(time.time() - t0), "秒", flush=True)
        b.step()
    np.savez_compressed(out, frames=np.concatenate(F), close=np.concatenate(C) if C else np.zeros((0, 5)), counts=np.array(N), base=np.array(base)); print("★ 書いた", out, len(F), flush=True)
