"""3,6/5：配線の補題の検査。列 a から中継を通って列 b を消すとき、位置と時刻の差のどんな余りも作れるか。
列を 15 マス × 20 世代ずらしても同じ列なので、差は Z^4 を (15d, 20)（d は 6 方向）で割った 2·15^3·20 = 135,000 個の余りで決まる。
決まった向きの順（6 方向をすべて含む）について、衝突の種類を選んで作れる余りの集合を順に広げ、全部になることを確かめる。
usage: python -X utf8 logic36_reach.py DIR [使ってよい種類の一覧.json か -] [終わりの向きの番号,…]"""
import json
import os
import sys

import numpy as np

import logic36_kinds as K
import logic36_r110 as R
from logic36_circuit import DD, V

MOD = 135000


def cls(L):
    """(時刻, x, y, z) → 余りの番号"""
    L = np.atleast_2d(L); q, r = np.divmod(L[:, 1:4], 15); t = L[:, 0] - 20 * q.sum(1); return (((r[:, 0] * 15 + r[:, 1]) * 15 + r[:, 2]) * 40 + t % 40)


def vec(c):
    """余りの番号 → 代表の (時刻, x, y, z)"""
    t = c % 40; c = c // 40; return np.stack([t, c // 225, c // 15 % 15, c % 15], 1)


# (15d, 20) と (-15d, 20) の和 (0, 40) が 0 なので時刻は mod 40。x を 15 ずらすのは時刻を 20 ずらすのと同じ（向きの符号によらず、mod 40 で +20 と -20 は同じ）
def spread(S, L, rng, cap=400):
    """集合 S に、衝突の一覧 L のどれかを足した集合"""
    L = np.unique(vec(np.unique(cls(L))), axis=0); L = L[rng.permutation(len(L))[:cap]]; out = np.zeros(MOD, bool); base = vec(np.flatnonzero(S))
    for l in L:
        out[cls(base + l)] = True
        if out.all():
            break
    return out


def paths(a, b):
    """a から b までの中継の向き（偶数台）。はじめの 2 台は a と直角の 2 つの軸、終わりの 2 台は b と直角の 2 つの軸を向き、6 方向をすべて含む"""
    import itertools
    perp = lambda u, v: np.dot(u, v) == 0; ax = lambda u: [abs(x) for x in u].index(1)
    for n in (6, 8):
        rng = np.random.default_rng(0)
        for _ in range(200000):
            s = [a]
            for _ in range(n):
                c = [d for d in DD if perp(d, s[-1])]; s.append(c[rng.integers(4)])
            if perp(s[-1], b) and set(s[1:]) == set(DD) and ax(s[2]) != ax(a) and ax(s[-2]) != ax(b):
                return s[1:]
    return None


if __name__ == "__main__":
    o = sys.argv[1]; R.init(o); rng = np.random.default_rng(1); T = K.table(R.TYPES); ok = set(json.load(open(sys.argv[2]))) if len(sys.argv) > 2 and sys.argv[2] != "-" else None; allok = True
    def lk(a, b):
        L = [k for k, (i, m) in T[tuple(a), tuple(b)].items() if ok is None or i in ok]; return np.array(L, np.int64)     # 時刻は mod 48 の代表。枠 1 つ分（48 世代）は下で足す
    ends = [DD[int(x)] for x in sys.argv[3].split(",")] if len(sys.argv) > 3 else DD                       # 終わりの向きを選べる
    for a in DD[4:5]:                                                      # 回転で、はじめの向きは +z だけでよい
        for b in ends:
            p = paths(a, b); ch = [a] + p + [b]; S = np.zeros(MOD, bool); S[0] = True; n = []
            for u, v in zip(ch, ch[1:]):
                S = spread(S, lk(u, v), rng); n.append(int(S.sum()))
            allok &= bool(S.all()); print("終わりの向き", b, "中継", len(p), p, "作れる余り", n, "全部" if S.all() else "★足りない", flush=True)
    print("★ 補題の検査に合格" if allok else "不合格")
