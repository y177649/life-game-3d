"""3,6/5：配線の補題の検査。列 a から中継を通って列 b を消すとき、位置と時刻の差のどんな余りも作れるか。
列を 15 マス × 20 世代ずらしても同じ列なので、差は Z^4 を (15d, 20)（d は 6 方向）で割った 2·15^3·20 = 135,000 個の余りで決まる。
はじめと終わりの向き 36 組と、軸を回す順 2 通りのそれぞれで、決まった向きの順（6 方向をすべて含む）について、衝突の種類を選んで作れる余りの集合を順に広げ、全部になることを確かめる。
usage: python -X utf8 logic36_reach.py DIR [使ってよい種類の一覧.json か -] [はじめの向きの番号,…]"""
import json
import os
import sys

import numpy as np

import logic36_kinds as K
import logic36_r110 as R
from logic36_circuit import DD, OR, V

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


def paths(a, b, turns=(1, 2)):
    """a から b までの中継の向き（偶数台）。続く 3 本の軸がいつも互いに違う（x, y, z を順に回る）道だけを使い、中継の中に 6 方向をすべて含む。
    こうすると、続く 2 つの衝突が同じ高さ（2 本に直角な軸の座標）を共有せず、どの中継の高さも区間の長さで動かせる"""
    ax = lambda u: [abs(x) for x in u].index(1); rng = np.random.default_rng(0); x, y = ax(a), ax(b)
    for n in range(8, 16, 2):
        for turn in turns:
            if (x + turn * (n + 1)) % 3 != y:
                continue
            for _ in range(2000):
                p = []
                for i in range(1, n + 1):
                    d = [0, 0, 0]; d[(x + turn * i) % 3] = int(rng.choice([-1, 1])); p.append(tuple(d))
                if all(sum(d == e for d in p[1:-1]) >= 1 for e in DD):      # 両端のほかに、6 方向がそろう
                    return p
    return None


if __name__ == "__main__":
    o = sys.argv[1]; R.init(o); rng = np.random.default_rng(1); ok = set(json.load(open(sys.argv[2]))) if len(sys.argv) > 2 and sys.argv[2] != "-" else None; allok = True
    def lk(a, b):
        return np.array(sorted(TT[tuple(a), tuple(b)]), np.int64)
    TT = {}                                                                # 向きの組 → 「a の枠 0 が b の枠 0 を消す」ときの、本当の時刻と位置の差（48 で割らない。余りは mod 40 なので、割ると違う余りになる）
    for i, r in enumerate(R.TYPES):
        if ok is None or i in ok:
            for mi in range(len(OR)):
                (da, ta, qa), (db, tb, qb) = K.lines_of(r, mi); TT.setdefault((da, db), set()).add((int(tb - ta), *(int(v) for v in qb - qa)))
    # はじめ 6 向き × 終わり 6 向き × 軸を回す順 2 通り。宇宙船の形は進む軸のまわりに対称とはかぎらないので、回転では減らさない
    for a in [DD[int(x)] for x in sys.argv[3].split(",")] if len(sys.argv) > 3 else DD:
        for b in DD:
            for turn in (1, 2):
                p = paths(a, b, (turn,)); ch = [a] + p + [b]; S = np.zeros(MOD, bool); S[0] = True; n = []
                for u, v in zip(ch, ch[1:]):
                    S = spread(S, lk(u, v), rng); n.append(int(S.sum()))
                allok &= bool(S.all()); print("向き", a, "→", b, "順", turn, "中継", len(p), "作れる余り", n, "全部" if S.all() else "★足りない", flush=True)
    print("★ 補題の検査に合格" if allok else "不合格")
