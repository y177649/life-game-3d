"""9 マス離した 2 本の線（(0,0) と (9,0)、どちらの級も 3 の倍数）で +1・−1 をする当て方を取り出し、宇宙船を置いて確かめる。
usage: python -X utf8 logic36_twolane.py DIR"""
import collections
import heapq
import json
import os
import sys

import numpy as np

import logic36_lanes as L
from logic36 import X, Z, key, unkey
from logic36_circuit import SH, V
from logic36_machine import fast

o = sys.argv[1]; L.init(os.path.join(o, "morph.json")); W = L.W; sh = json.load(open(os.path.join(o, "morph.json")))["shapes"]
E = np.concatenate([np.c_[L.edges(0, 0, 0), np.zeros(len(L.H) * 5, np.int64)], np.c_[L.edges(9, 0, 0), np.ones(len(L.H) * 5, np.int64)]])
E = E[(E[:, 0] != E[:, 1]) | (E[:, 2] != 0)]; from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

ids, inv = np.unique(E[:, :2], return_inverse=True); inv = inv.reshape(-1, 2)
_, lab = connected_components(coo_matrix((np.ones(len(E), np.int32), (inv[:, 0], inv[:, 1])), (len(ids),) * 2), connection="strong")
E = E[lab[inv[:, 0]] == lab[inv[:, 1]]]; out = collections.defaultdict(dict)          # 行って戻れる所だけ
for a, b, mz, c, l in E.tolist():
    out[a].setdefault((b, mz), (l, c))
dec = lambda s: (s // (W * W * 15), s // (W * 15) % W - 40, s // 15 % W - 40, s % 15); print("行って戻れる状態", len(out), collections.Counter(len(sh[dec(s)[0]]) for s in out))
best = collections.defaultdict(list)
for s0 in out:                                                         # 各状態から、(状態, z の移動) ごとに最短の当て方
    if len(sh[dec(s0)[0]]) > 8:
        continue
    seen = {(s0, 0): None}; cur = [(s0, 0)]; got = {}
    while cur and len(got) < 2:
        nx = []
        for s, z in cur:
            for (b, mz), lc in out[s].items():
                q = z + mz; n = (b, q)
                if abs(q) > 400 or n in seen:
                    continue
                seen[n] = ((s, z), lc); nx.append(n)
                if b == s0 and q and (q > 0) not in {g > 0 for g in got}:
                    w, m = [], n
                    while seen[m]:
                        m, x = seen[m][0], seen[m][1]; w.append(x)
                    got[q] = tuple(w[::-1])
        cur = nx
    for q, w in got.items():
        best[(s0, q)].append(w)
R = []
for (s0, q), ws in sorted(best.items(), key=lambda v: (-v[0][1], len(v[1][0]))):
    k, x, y, z = dec(s0); ws = sorted(set(ws), key=len); print(f"{q // 15:+d}", "静物の位置", (x, y), "当て方", len(ws[0]), "回", ws[0], "z", z, flush=True)
    for w in ws[:40]:
        c = [np.array(sh[k], np.int64) + [x, y, z]]; gap = 144                        # 宇宙船を gap 世代ごとに当てる
        for i, (l, cl) in enumerate(w):
            t = -40 - gap * i; c.append(SH[Z].at(0) + [9 * l, 0, cl + 15 * (-4 - 8 * i)])
        e = unkey(fast(key(np.concatenate(c)), 20 * (8 * len(w) + 14))); good = np.array_equal(np.unique(e, axis=0), np.unique(np.array(sh[k]) + [x, y, z + q], axis=0))
        if good:
            R.append([q // 15, [k, x, y, z], w]); break
print("置いて確かめて正しいもの", collections.Counter(r[0] for r in R)); [print(r) for r in R if r[0] > 0][:5]; json.dump(R, open(os.path.join(o, "twolane.json"), "w"))
