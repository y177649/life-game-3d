"""3,6/5：logic36_whole.py の途中の形を、論理の計算（logic36_logic.py）が予想する宇宙船の有無と 1 隻ずつ比べる。
usage: python -X utf8 logic36_compare.py DIR 置き方 はじめの数,… コマの数 途中の形.npz"""
import sys

import numpy as np

import logic36_r110 as R
from logic36 import GP, P
from logic36_layout_proof import check
from logic36_logic import read_layout, simulate
from logic36_whole import at


def compare(o, D, n0, F, T, c, G=None):
    """戻り値：{列: [(枠, 場所, 予想, 実際)]}（食い違いだけ）、比べた数"""
    G = G or check(o, D)[2]; ix, S, al = simulate(D, n0, F, T); has = set(map(tuple, c.tolist())); ev = {n: [] for n in D["L"]}; bad, k = {}, 0
    for a, ka, b, kb, m in D["kill"]:
        ev[a].append(ka); ev[b].append(kb)
    for n, l in D["L"].items():
        if n[0] in "LK" and "." in n or not ev[n]:
            continue
        pos = (T - l[1] - GP * S) / P; lo = G[n] + 4 if n != "START" else -10**9
        for j in np.flatnonzero((pos > lo) & (pos < max(ev[n]) + 4)):
            if min(abs(pos[j] - e - 1) for e in ev[n]) < 3.5:                # 衝突の途中は比べない
                continue
            x = [tuple(v) in has for v in at(l, S[j], T).tolist()]; k += 1; v = 1 if all(x) else 0 if sum(x) < len(x) / 2 else -1
            if v != int(al[ix[n], j]):
                bad.setdefault(n, []).append((int(S[j]), round(float(pos[j]), 1), int(al[ix[n], j]), v))
    return bad, k


if __name__ == "__main__":
    o, path, n0, F, f = sys.argv[1], sys.argv[2], [int(x) for x in sys.argv[3].split(",")], int(sys.argv[4]), sys.argv[5]; R.init(o); D = read_layout(path); z = np.load(f); T = int(z["t"]); bad, k = compare(o, D, n0, F, T, z["c"]); print("時刻", T, "比べた宇宙船", k, "食い違う列", len(bad))
    for n, v in sorted(bad.items(), key=lambda x: D["L"][x[0]][1]):
        print(n, len(v), "（枠, 場所, 予想, 実際）", v[:3], v[-1])
