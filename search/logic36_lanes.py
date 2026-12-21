"""銃を置ける間隔の線（1 本、または SEP マス以上離れた 2 本）だけで、静物を上下に動かせるかを調べる。
状態 = (静物の形, 横の位置, z mod 15)。各線の宇宙船の級（z mod 15）は c0+3i だけ（横からの衝突で 3 の倍数だけずらせるため）。
強連結成分の中に、z が増える閉路・減る閉路があるかを調べる（当てる回数に上限はない）。

usage: python -X utf8 logic36_lanes.py DIR SEP
"""
import json
import os
import sys
from multiprocessing import Pool

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

H = None
W = 80


def init(f):
    global H
    H = np.array(json.load(open(f))["hits"], np.int64)


def edges(lx, ly, r):
    """線 (lx, ly)、級 ≡ r (mod 3) の宇宙船でできる移り変わり"""
    k, dx, dy, dz, k2, mx, my, mz = H.T; out = []
    for c in range(r, 15, 3):
        z = (c - dz) % 15; x, y = lx - dx, ly - dy
        a = ((k * W + x + 40) * W + y + 40) * 15 + z; b = ((k2 * W + x + mx + 40) * W + y + my + 40) * 15 + (z + mz) % 15
        out.append(np.stack([a, b, mz, np.full(len(a), c)], 1))
    return np.concatenate(out)


def job(a):
    lanes = a; E = np.concatenate([np.c_[edges(*l), np.full(len(H) * 5, i)] for i, l in enumerate(lanes)])
    E = E[(E[:, 0] != E[:, 1]) | (E[:, 2] != 0)]; ids, inv = np.unique(E[:, :2], return_inverse=True); inv = inv.reshape(-1, 2); n = len(ids)
    _, lab = connected_components(coo_matrix((np.ones(len(E), np.int8), (inv[:, 0], inv[:, 1])), (n, n)), connection="strong")
    ok = lab[inv[:, 0]] == lab[inv[:, 1]]; e = inv[ok]; w = E[ok, 2]; res = {}
    if len(e) == 0:
        return lanes, {}
    for s, nm in ((1, "+"), (-1, "-")):                       # 最長路が止まらない成分 ＝ 正の閉路がある
        u, v = np.unique(e, return_inverse=True); v = v.reshape(-1, 2); d = np.zeros(len(u), np.int64)
        for _ in range(len(u) + 2):
            d2 = d.copy(); np.maximum.at(d2, v[:, 1], d[v[:, 0]] + s * w)
            if np.array_equal(d, d2) or d2.max() > 6000:
                break
            d, d0 = d2, d
        else:
            d = d0
        if not np.array_equal(d, d2):
            res[nm] = sorted({int(ids[i]) // (W * W * 15) for i in u[d2 > d]})[:8]
    return lanes, res


def main():
    o, sep = sys.argv[1], int(sys.argv[2]); f = os.path.join(o, "morph.json"); J = [((0, 0, 0),)]
    J += [((0, 0, 0), (a, b, r)) for a in range(sep, 20) for b in range(0, 20) for r in range(3)]
    n = {}; out = []
    with Pool(8, init, (f,)) as p:
        for l, r in p.imap_unordered(job, J):
            k = "".join(sorted(r)); n[k] = n.get(k, 0) + 1
            if r:
                out.append([l, r])
            if len(l) == 1 or ("+" in r and "-" in r and n[k] <= 6):
                print(l, r, flush=True)
    print("線の置き方ごとの、できる向きの数", n); json.dump(out, open(os.path.join(o, f"lanes_sep{sep}.json"), "w"))


if __name__ == "__main__":
    main()
