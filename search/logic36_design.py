"""3,6/5：±1 の部品（logic36_module.py）に、0 の判定と、まとめて開閉する信号線をつなげるかの検査。設計は docs/DESIGN_COUNTER.md。
zero：横から来る宇宙船 1 隻の当て方の総当たり。数 0 なら 6 隻続けて食べられて静物は無傷、数 1〜3 なら 6 隻とも素通り、を満たすものを残す
wire：線と平行に下りる信号線 1 本で、いくつのずらす列を（自分は無傷で）消せるか。線ごとに要る信号線の最少の本数
usage: python -X utf8 logic36_design.py DIR zero|wire"""
import collections
import itertools
import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np

import logic36_r110 as R
from logic36 import key, unkey
from logic36_circuit import SH, V
from logic36_machine import NB27, _run
from logic36_module import trees

DS = [(1, 0, 0), (-1, 0, 0), (0, 1, 0), (0, -1, 0)]; go = lambda c, n: unkey(_run(key(c), n, NB27, 32767)); st = lambda c: set(map(tuple, c.tolist()))


def probe(d, u, v, cl):
    """向き d、横のずれ (u, v)、級 cl の宇宙船の位置（静物の最小の角が原点）"""
    ax = [abs(x) for x in d].index(1); o = [k for k in range(3) if k != ax]; q = np.zeros(3, np.int64); q[o[0]], q[o[1]] = u, v
    return q - np.round(SH[d].at(0).mean(0)).astype(int) + np.array(d) * (cl - 45)


def zero_job(a):
    B, d = np.array(a[0], np.int64), a[1]; B = B - B.min(0); n = 0; one = []; good = []; T = 48 * 6 + 160
    for u, v, cl in itertools.product(range(-9, 10), range(-9, 10), range(15)):
        q = probe(d, u, v, cl); n += 1
        if st(go(np.concatenate([SH[d].at(0) + q, B]), 140)) != st(B):
            continue
        one.append((u, v, cl)); six = np.concatenate([SH[d].at(-48 * s) + q for s in range(6)]); free = np.concatenate([SH[d].at(T - 48 * s) + q for s in range(6)]); up = [B + [0, 0, 15 * k] for k in (1, 2, 3)]
        if st(go(np.concatenate([six, B]), T)) == st(B) and all(st(go(np.concatenate([six, b]), T)) == st(np.concatenate([free, b])) for b in up):
            good.append((u, v, cl))
    return n, one, good


def lineset(lib, t0, z0, d, shift):
    """級の列 (t0, z0) に入る、向き d・ずれ shift のずらす列を消せる下向きの信号線（時刻 mod 48、x、y、級）の集合"""
    LK = np.array(R.LK((0, 0, -1), d)); res = []
    for od, dt, x, y, z, _, _ in lib[str(shift)]:
        if tuple(od) == d:
            for k in range(12):                                             # ずらす列の高さ 15k。20k + 20k は k = 12 で mod 48 をひと回り以上
                t = t0 + dt + 20 * k - LK[:, 0]; qz = -(z0 + z + 15 * k - LK[:, 3]); m = qz // 15; res.append(((((t - 20 * m) % 48 * 200 + x - LK[:, 1] + 100) * 200 + y - LK[:, 2] + 100) * 15 + qz - 15 * m))
    return np.unique(np.concatenate(res))


def parts(xs):
    if not xs:
        yield []; return
    for r in range(len(xs)):
        for c in itertools.combinations(xs[1:], r):
            g = [xs[0], *c]
            for p in parts([x for x in xs if x not in g]):
                yield [g] + p


def main():
    o = sys.argv[1]; D = json.load(open(os.path.join(o, "module_words.json")))
    if sys.argv[2] == "zero":
        T = [(D[i]["block"], d, i) for i in (0, 5) for d in DS]; out = []   # 8 組の静物の形は 2 種類（組 0 と組 5）
        with ProcessPoolExecutor(int(os.environ.get("NP", 8))) as p:
            for (B, d, i), (n, one, good) in zip(T, p.map(zero_job, T)):
                print("組", i, "向き", d, "試した", n, "食べられて静物が無傷", len(one), "続けて 6 隻と数 1〜3 でも正しい", len(good), flush=True); out.append(dict(module=i, block=B, dir=d, good=good))
        json.dump(out, open("runs/logic_3-6-5_zero.json", "w")); return
    R.init(o); lib = json.load(open(os.path.join(o, "shiftlib.json")))
    for i, Di in enumerate(D):
        for l in (0, 1):
            g = Di["guns"][l]; tr = trees(Di["classes"][l], g); ln = {g: (0, g)}; E = [(v, p) for v, p in tr.items() if p]
            for v, (u, s) in E:
                w = lib[str(s)][0][5]; ln[v] = (ln[u][0] + w[0], ln[u][1] + w[3])
            L = {(e, d): lineset(lib, *ln[E[e][1][0]], d, E[e][1][1]) for e in range(len(E)) for d in DS}; ok = {}
            for r in range(1, len(E) + 1):
                for c in itertools.combinations(range(len(E)), r):
                    ok[c] = 0
                    for d in DS:
                        I = L[c[0], d]
                        for e in c[1:]:
                            I = np.intersect1d(I, L[e, d])
                        ok[c] = max(ok[c], len(I))
            b = min((p for p in parts(list(range(len(E)))) if all(ok[tuple(x)] for x in p)), key=len, default=None); print("組", i, "線", l, "ずらす列", len(E), "信号線の最少", b and len(b), b and [[E[e] for e in x] for x in b], flush=True)


if __name__ == "__main__":
    main()
