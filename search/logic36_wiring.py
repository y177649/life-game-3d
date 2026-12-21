"""配線の確認：NOT をつないで、信号の列をどの位置・どの時刻（48 世代で 1 枠）にも動かせるか。
向き 6 つを点、「消す側 → 消される側」の差 (Δτ, Δq) を辺とし、+z に戻る回り道の差が作る格子を求める。
格子が Z^4 全体（行列式 1）で、回り道の差が空間のすべての向きに広がっていれば、どの差も作れる。

usage: python logic36_wiring.py kills.json
"""
import json
import sys

import numpy as np

from logic36_circuit import DD, GP, P, Z, links


def hnf(rows):
    """整数の行の張る格子の、階段の形の基底"""
    basis = {}
    def add(v):
        v = [int(x) for x in v]
        for i in range(4):
            if v[i] == 0:
                continue
            if i not in basis:
                basis[i] = v; return
            b = basis[i]
            while v[i]:
                q = b[i] // v[i]; b, v = v, [x - q * y for x, y in zip(b, v)]
            basis[i] = b
    for r in rows:
        add(r)
    return basis


types = json.load(open(sys.argv[1])); E = {(a, b): links(types, a, b)[:, :4] for a in DD for b in DD if abs(np.dot(a, b)) == 0}
pot = {Z: np.zeros(4, np.int64)}                                        # +z から各向きへの道（木）
while len(pot) < 6:
    for (a, b), L in E.items():
        if a in pot and b not in pot:
            pot[b] = pot[a] + L[0]
gen = [(GP, 0, 0, 0)] + [(P, *(15 * np.array(d))) for d in DD]           # 枠のずらしと、列に沿って 1 周期ずらす
for (a, b), L in E.items():
    gen += [tuple(r) for r in np.unique(pot[a] + L - pot[b], axis=0)]
B = hnf(gen); print("格子の行列式", np.prod([abs(B[i][i]) for i in range(4)]) if len(B) == 4 else "次元が足りない", "差の数", len(gen))
