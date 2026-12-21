"""3,6/5：logic36_r110.py の置き方を無限に並べても、ルール 110 のとおりに動くことを、有限個の検査で確かめる。
考え方：2 つの部品のセルが、いつもどれかの軸で 3 マス以上離れていれば、両方に隣りあうマスはなく、互いに影響しない。
 1. 銃：48 世代ごとに「同じ芯＋列の上の新しい宇宙船 1 つ」に戻る。芯が入る箱を求める
 2. 衝突：消す列と消される列の宇宙船の有無を、続く 4 枠の 4^4 通りすべて（ド・ブラウン列）で流し、
    消す側は残り、消される側は「消す側がいないときだけ」残り、48 世代に 1 度は余分なセルがなくなる。乱れが入る箱を求める
 3. 間隔：列の通り道（無限に長い角柱）・銃の箱・衝突の箱が、マスのずれ j（|j|<=400）のどれでも 3 マス以上離れている
    （T の成分は 50 以上、座標は 20000 未満なので、|j|>400 は調べなくてよい）
 4. 論理：5 マスの 32 通りすべてで、次の段がルール 110 と同じ
usage: python -X utf8 logic36_r110_proof.py plan.json [番号...]"""
import itertools
import json
import sys
import time
from multiprocessing import Pool

import numpy as np

import logic36_r110 as R
import logic36_r110_run as U
from logic36 import key
from logic36_circuit import DD, GP, P, SH, V, Z

INF = 10**7


def ship(l, s, t):
    return SH[l[0]].at(t - l[1] - GP * s) + l[2]


def width():
    """宇宙船のセルの、基準位置からの範囲（すべての向き・位相）：進む向きと、横の向き"""
    a, b = [], []
    for d in DD:
        i = R.ax(d)
        for t in range(P):
            c = SH[d].at(t); u = np.delete(c, i, 1); a += [u.min(), u.max()]
            x = c[:, i] * d[i]; b += [x.min(), x.max()]
    return min(a), max(a), min(b), max(b)


WA, WB, FA, FB = width()


def isin(a, b):
    return np.isin(key(a), key(b)) if len(a) and len(b) else np.zeros(len(a), bool)


def bbox(b, c):
    if len(c):
        b[0] = np.minimum(b[0], c.min(0)); b[1] = np.maximum(b[1], c.max(0))


def far3(a, b):
    """a と b のセルが、どの組も 3 マス以上（どれかの軸で）離れているか"""
    if not len(a) or not len(b):
        return True
    k = np.sort(key(b)); g = np.array(list(itertools.product(range(-2, 3), repeat=3))); q = key((a[:, None] + g).reshape(-1, 3)); p = np.minimum(np.searchsorted(k, q), len(k) - 1); return not (k[p] == q).any()


def back(x, l):
    """銃が反対向きにも出す宇宙船の列：いちばん後ろの宇宙船から求める（x は時刻 480 のセル）"""
    i = R.ax(l[0]); e = tuple(-v for v in l[0]); z = x @ V(*e); c = x[z > z.max() - 24]; k = U.canon(c)
    for f in range(P):
        y = SH[e].at(f)
        if len(y) == len(c) and U.canon(y) == k:
            return e, 480 - f, c.min(0) - y.min(0)


def gun(a):
    nm, c, l, s0 = a; C = U.Sim(c, 18); C.run(480); bl = back(C.cells(), l); C = U.Sim(c, 18)
    box = [np.full(3, INF), np.full(3, -INF)]; core = {}; T1 = 480
    if bl is None:
        return nm, False, None, None, None
    for t in range(T1 + GP + 1):
        rest = C.cells(); got = []
        for w in (l, bl):
            sh = []
            for s in range(-60, 61) if w is bl else range(s0, s0 + 60):
                y = ship(w, s, t)
                if isin(y, rest).all():
                    r2 = rest[~isin(rest, y)]
                    if far3(y, r2):
                        sh.append(s); rest = r2
            got.append(sh)
        bbox(box, rest)
        if t in (T1, T1 + GP):
            core[t] = (rest, got)
        C.run(1)
    (x, p), (y, q) = core[T1], core[T1 + GP]; run_ = lambda v: v == list(range(v[0], v[-1] + 1)) if v else False
    ok = len(x) == len(y) and isin(x, y).all() and all(run_(u) and v == u + [u[-1] + 1] for u, v in zip(p, q)) and p[0][0] == s0
    return nm, bool(ok), [box[0].tolist(), box[1].tolist()], len(x), bl


def debruijn(k, n):
    a = [0] * k * n; out = []

    def db(t, p):
        if t > n:
            if n % p == 0:
                out.extend(a[1:p + 1])
        else:
            a[t] = a[t - p]; db(t + 1, p)
            for j in range(a[t - p] + 1, k):
                a[t] = j; db(t + 1, t)
    db(1, 1); return out + out[:n - 1]


def event(a):
    """A：消す列、B：消される列（B の枠は A の枠 + sh）。窓 ±W の中だけで宇宙船を出し入れする"""
    nm, A, B = a; W = 105; i, j = R.ax(A[0]), R.ax(B[0]); da, db = V(*A[0]), V(*B[0]); X = A[2].copy(); X[i] = B[2][i]; X[j] = A[2][j]; cross = A[2] + (B[2] - A[2]) * np.abs(da)   # A の上で B に出会う点
    cb = B[2] + (A[2] - B[2]) * np.abs(db); ta = A[1] + P * np.dot(cross - A[2], da) / 15; tb = B[1] + P * np.dot(cb - B[2], db) / 15      # それぞれが交点に着く時刻（枠 0）
    seq = debruijn(4, 4); n = len(seq); h = W * P / 15; pos = lambda t, t0, s: (t - t0 - GP * s) * 15 / P
    t = int(np.floor(min(ta, tb) - h)) - 1; end = int(max(ta, tb) + GP * n + h); live = {}; C = U.Sim(np.zeros((0, 3), np.int64), 16); box = [np.full(3, INF), np.full(3, -INF)]; quiet = np.ones(GP, bool); sbad = 0
    while t <= end:
        x = C.cells(); add = []; nom = []
        for who, L, t0 in (("A", A, ta), ("B", B, tb)):
            for s in range(max(0, int((t - t0 - h) // GP) - 1), min(n, int((t - t0 + h) // GP) + 2)):
                on = seq[s] & 1 if who == "A" else seq[s] >> 1; u = pos(t, t0, s); w = (who, s)
                if not on or not -W <= u <= W:
                    if w in live:
                        y = ship(L, s, t); live.pop(w)
                        if not (who == "B" and seq[s] == 3):
                            if not isin(y, x).all():
                                return nm, False, f"出口で壊れている {w}", None
                            x = x[~isin(x, y)]
                            if not far3(y, x):
                                return nm, False, f"出口で近い {w}", None
                    continue
                y = ship(L, s, t)
                if w not in live:
                    if u > -W + 1:
                        return nm, False, "入口の時刻", None
                    live[w] = 1; add.append(y)
                if who == "B" and seq[s] == 3:                              # 消される宇宙船：まだ無傷の間だけ数える
                    if live[w] and (len(add) and add[-1] is y or (isin(y, x).all() and u < 30)):
                        nom.append(y)
                    else:
                        live[w] = 0
                else:
                    nom.append(y)
        for y in add:
            if not far3(y, x):
                return nm, False, "入口で近い", None
        x = np.concatenate([x] + add); C.m = len(x); C.cur[:C.m] = key(x); N = np.concatenate(nom) if nom else x[:0]
        e1, e2 = x[~isin(x, N)], N[~isin(N, x)]; bbox(box, e1); bbox(box, e2)
        if len(e1) + len(e2):
            quiet[t % GP] = False
        C.run(1); t += 1
    if not quiet.any() or C.m:
        return nm, False, f"余分なセル {C.m} 静かな位相 {int(quiet.sum())}", None
    if box[0][0] < INF:
        r = max(abs(box[0] - cross)[[i]].max(), abs(box[1] - cross)[[i]].max(), abs(box[0] - cb)[[j]].max(), abs(box[1] - cb)[[j]].max())
        if r > W - 30:
            return nm, False, "箱が窓より大きい", None
    return nm, True, int(quiet.sum()), [box[0].tolist(), box[1].tolist()]


def prove(pl, pool):
    Q, guns, sl, jl = U.setup(pl, 5, 2, 1); T = Q.T; L = dict(Q.L)
    if jl is None:
        return False, "J が置けない"
    if (np.abs(T) < 50).any():
        return False, "T が小さい"
    # 4. 論理（5 マスの 32 通り。外は 0）
    rule = lambda e: [110 >> (4 * (e[i - 1] if i else 0) + 2 * e[i] + (e[i + 1] if i < 4 else 0)) & 1 for i in range(5)]; bad = 0
    if not len(sl):
        return False, "使える枠がない"
    for c in itertools.product((0, 1), repeat=5):                          # 使う枠すべて、3 段
        q = U.Logic(pl, 5, {(i, s) for i in range(5) for s in sl if not c[i]}); q.s0 = Q.s0
        for s in sl:
            e = list(c)
            for g in range(4):
                bad += [q.bit("S", i, s + g * Q.K) for i in range(5)] != e; e = rule(e)
    if bad:
        return False, f"論理が違う {bad}"
    g = pool.map(gun, [(nm, c, L[nm], Q.s0[nm]) for nm, c in guns.items()], 1)
    if not all(x[1] for x in g):
        return False, ("銃", [x[0] for x in g if not x[1]])
    L["J"] = jl; kl = [(a, b, j, Q.K if b == "S" else 0) for a, b, j in pl["kill"]] + [("J", "S", 0, 0)]
    ev = pool.map(event, [((a, b, j), (L[a][0], L[a][1], L[a][2] + j * T), (L[b][0], L[b][1] + GP * sh, L[b][2])) for a, b, j, sh in kl], 1)
    if not all(x[1] for x in ev):
        return False, ("衝突", [x[:3] for x in ev if not x[1]])
    # 3. 箱の一覧：(名前, 下, 上)
    O = []
    for nm, l in L.items():
        i = R.ax(l[0]); lo, hi = l[2] + WA, l[2] + WB; lo, hi = lo.copy(), hi.copy(); lo[i], hi[i] = -INF, INF
        if nm in guns:
            b = next(x[2] for x in g if x[0] == nm)
            if sum(l[0]) > 0:
                lo[i] = b[0][i]
            else:
                hi[i] = b[1][i]
        O.append((("列", nm), lo, hi))
    for x in g:                                                            # 銃が反対向きに出す宇宙船の通り道
        l = x[4]; i = R.ax(l[0]); lo, hi = l[2] + WA, l[2] + WB; lo, hi = lo.copy(), hi.copy()
        lo[i], hi[i] = (x[2][0][i], INF) if sum(l[0]) > 0 else (-INF, x[2][1][i]); O.append((("裏", x[0]), lo, hi))
    O += [(("銃", x[0]), np.array(x[2][0]), np.array(x[2][1])) for x in g] + [(("衝突", x[0]), np.array(x[3][0]), np.array(x[3][1])) for x in ev if x[3][0][0] < INF]
    assert max(np.abs(v)[np.abs(v) < INF].max() for o in O for v in o[1:]) < 20000
    J = np.arange(-400, 401); ng = []; mn = INF
    for (na, la, ha), (nb, lb, hb) in itertools.product(O, O):             # b を j*T ずらす
        gap = np.maximum(lb + J[:, None] * T - ha, la - hb - J[:, None] * T).max(1)
        for q in np.flatnonzero(gap < 3):
            j = int(J[q])
            if na == nb and j == 0:
                continue
            if na[0] == nb[0] == "列" and ((na[1], nb[1], -j) in [x[:3] for x in kl] or (nb[1], na[1], j) in [x[:3] for x in kl]):
                continue
            if {na[0], nb[0]} in ({"列", "銃"}, {"裏", "銃"}, {"列", "裏"}) and na[1] == nb[1] and j == 0:
                continue
            if {na[0], nb[0]} == {"列", "衝突"}:
                (li, e, w) = (na[1], nb[1], -j) if na[0] == "列" else (nb[1], na[1], j)   # 列 li を w*T ずらしたものと、衝突 e（消される側が 0 番のマス）
                if (li, w) in ((e[0], e[2]), (e[1], 0)):
                    continue
            ng.append((na, nb, j, int(gap[q])))
        mn = min(mn, int(gap[gap >= 3].min()))
    return not ng, dict(銃=len(g), 衝突=len(ev), 部品=len(O), 近すぎ=ng[:6], 近すぎの数=len(ng), いちばん小さい間隔=mn, 使える枠=len(sl), 静かな位相の最小=min(x[2] for x in ev))


if __name__ == "__main__":
    pls = json.load(open(sys.argv[1])); pls = pls if isinstance(pls, list) else [pls]; R.init("results/logic36_parts")
    print("宇宙船の幅（横）", WA, WB, "進む向き", FA, FB, flush=True)
    with Pool(8) as pool:
        for i in [int(v) for v in sys.argv[2:]] or range(len(pls)):
            t0 = time.time(); ok, r = prove(pls[i], pool); print(i, "K", pls[i]["K"], "★ 証明できた" if ok else "だめ", r, f"{time.time() - t0:.0f} 秒", flush=True)
