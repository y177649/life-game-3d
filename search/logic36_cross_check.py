"""3,6/5：丸ごとの計算に使う速い計算（logic36_cluster.py の Board）を、作者のプログラムを見ない別の AI が書いた計算（independent/ca.py の step）と、機械の盤面の全部のセルで比べる。
はじめの形から Board で進め、決めた世代に来たら、そこから何も取り除かずに両方で同じだけ進めて、every 世代ごとに全部のセルが同じかを見る。
比べる区間は、静物が動く時（数が変わる 400 世代ほど前から）を入れて選ぶ。
usage: python -X utf8 logic36_cross_check.py DIR 置き方 はじめの形.npy はじめの数,… 長さ every 出力.json 世代 [世代 …]"""
import json
import os
import sys
import time

import numpy as np

import logic36_r110 as R
from logic36_cluster import Board
from logic36_compile import module
from logic36_layout_proof import check, settle
from logic36_logic import read_layout
from logic36_whole import counts, cull, cull_table

if __name__ == "__main__":
    o, path, f0, n0, span, every, out = sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4], int(sys.argv[5]), int(sys.argv[6]), sys.argv[7]; marks = sorted(int(x) for x in sys.argv[8:]); assert all(m % 4 == 0 for m in marks) and every % 4 == 0 and span % every == 0
    sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "independent")); import ca
    R.init(o); D = settle(read_layout(path)); G = check(o, D)[2]; ev = {n: [] for n in D["L"]}; [(ev[a].append(ka), ev[c].append(kb)) for a, ka, c, kb, m in D["kill"]]; TW = cull_table(o, D, G, ev); B = np.array(module(o)[0].D["block"], np.int64)
    c0 = np.load(f0).astype(np.int64); b = Board(); b.add(c0); t0 = time.time(); res = []; good = True; print("はじめのセル", len(c0), flush=True)
    for m in marks:
        while b.t < m:
            b.step()
            if b.t % 400 < b.n:
                cull(b, TW)
        c = b.cells(); x = Board(); x.add(c); k = ca.pack(c); assert np.array_equal(ca.unpack(k), c); n1 = counts(x, D, B); bad = 0
        for g in range(every, span + 1, every):
            while x.t < g:
                x.step()
            k = ca.step(k, every); y = np.sort(ca.pack(x.cells())); same = np.array_equal(y, np.sort(k)); bad += not same
            print("世代", m + g, "速い計算", len(y), "別の計算", len(k), "★ 全部のセルが同じ" if same else "違う", round(time.time() - t0), "秒", flush=True)
        n2 = counts(x, D, B); good &= not bad; res.append(dict(gen=m, span=span, every=every, cells=len(c), cells_end=len(k), counts=[n1, n2], mismatches=bad)); print("区間", m, "〜", m + span, "数", n1, "→", n2, "★ 一致" if not bad else "不合格", flush=True)
        json.dump(dict(layout=path, start=n0, start_cells=len(c0), intervals=res), open(out, "w"))
    print("★ 合格" if good else "不合格")
