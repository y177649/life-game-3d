"""3,6/5：一般の配線プログラムが作った機械を丸ごと動かしながら、動画のための記録を取る（計算は logic36_delta.py と同じ。近似なし）。
usage: python -X utf8 logic36_general_record.py DIR 置き方 はじめの数,… 終わりの世代 出力フォルダ 間隔（48 の倍数） [細かく取る始まり-終わり …]
記録：f_世代.npy = その世代の全部の塊の中心（int32）。c_世代.npy = 指定した世代の間、4 世代ごとの、静物のまわりのセル（カウンター、x、y、z）。meta.json = 数の移りかわり、照合した数
9,600 世代ごとに、論理の計算の予想と 1 隻ずつ照合する（食い違えば止まる）"""
import json
import os
import sys
import time

import numpy as np

import logic36_r110 as R
from logic36 import GP
from logic36_compile import module
from logic36_delta import Delta, compare_fast
from logic36_layout_proof import settle
from logic36_logic import read_layout, simulate
from logic36_whole import counts, cull_table, start

if __name__ == "__main__":
    o, path, n0, T, out, E = sys.argv[1], sys.argv[2], [int(x) for x in sys.argv[3].split(",")], int(sys.argv[4]), sys.argv[5], int(sys.argv[6]); W = [tuple(map(int, x.split("-"))) for x in sys.argv[7:]]; assert E % GP == 0; os.makedirs(out, exist_ok=True)
    R.init(o); D = settle(read_layout(path)); B = np.array(module(o)[0].D["block"], np.int64); t0 = time.time(); FR = D["N"] * GP; F = T // FR + 2; end, log = simulate(D, n0, F)
    b, T0, G, ev = start(o, D, dict(zip(sorted(D["regs"]), n0))); base = [(np.array(D["base"][r][0]) + B.min(0)).tolist() for r in sorted(D["base"])]; hist, tot = [], 0; d = Delta(b, cull_table(o, D, G, ev)); print("用意", round(time.time() - t0), "秒", "はじめのセル", d.population(), flush=True)

    def meta():
        json.dump(dict(layout=path, start=n0, T0=T0, FR=FR, gens=int(d.t - T0), counts=hist, base=base, compared=tot, mismatches=0, every=E), open(out + "/meta.tmp", "w")); os.replace(out + "/meta.tmp", out + "/meta.json")
    while d.t < T0 + T:
        g = d.t - T0
        if g % E == 0:
            x = d.rows(); np.save(f"{out}/f_{g:09d}.npy", (x[:, 1:] + d.b.size[x[:, 0]] // 2).astype(np.int32))
        if any(x <= g <= y for x, y in W):
            x = d.rows(); a = []
            for r, q in enumerate(base):
                p = x[:, 1:] - q; m = (np.abs(p + d.b.size[x[:, 0]] // 2) < [70, 70, 90]).all(1)
                for i, v in zip(x[m, 0], p[m]):
                    c = d.b.shape[i] + v; c = c[(np.abs(c) <= [40, 40, 60]).all(1)]; a.append(np.c_[np.full(len(c), r), c])
            np.save(f"{out}/c_{g:09d}.npy", np.concatenate(a).astype(np.int16) if a else np.zeros((0, 4), np.int16))
        d.step(); g = d.t - T0
        if g % 400 == 0:
            d.cull(); c = counts(d, D, B)
            if None not in c and (not hist or hist[-1][1] != c):
                hist.append((int(g), c)); print("★ 数", c, "世代", g, round(time.time() - t0), "秒", flush=True)
        if g % 9600 == 0:
            bad, k = compare_fast(o, D, n0, F, d.t, d.cells(), G); assert not bad, (g, bad); tot += k; meta(); print("照合", tot, "隻 ★ 一致 世代", g, round(time.time() - t0), "秒", flush=True)
    meta(); print("★ 終わり", flush=True)
