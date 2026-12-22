"""3,6/5：銃と「片方だけ無傷で残る衝突」だけで、1 次元セルオートマトンのルール 110 を動かす。
1 マスの回路（銃 18 台）を T ずつずらして並べる。新しい c = NOR( U, W )、U = ¬c∧¬r、W = l∧c∧r。
  S : 状態の列。U と W の写しに消される      Nc: S に消されて ¬c。そのあと r に消されて U になる
  W : ¬c・¬r・¬l に消されて l∧c∧r            つなぎ: 中継の銃（2 台で同じ値、3 台で否定）
列のつながりに輪があるので、衝突の種類・向き・長さ（15 マス単位）を、位置と時刻がぴったり合うものから選ぶ。
枠 s の S は、枠 s-K の S（左・自分・右）で決まる。K 個の独立なルール 110 が同時に動く。
ほかの列どうし（無限に並べたときの、どのマスとの間でも）が近づかないことも、組むときに確かめる。
usage: python -X utf8 logic36_r110.py DIR [秒]"""
import itertools
import json
import os
import sys
import time
from multiprocessing import Pool

import numpy as np

from logic36_circuit import DD, GP, OR, P, V, Z, after, before, gunlib, links, orient_off

TYPES = LIB = None; CACHE = {}; GAP, TMIN = 11, int(os.environ.get("TMIN", 150))


def init(o):
    global TYPES, LIB
    TYPES = json.load(open(os.path.join(o, "kills.json"))); LIB = gunlib(os.path.join(o, "gunlib.pkl"))


def LK(dk, dv):
    if (dk, dv) not in CACHE:
        CACHE[dk, dv] = links(TYPES, dk, dv)
    return CACHE[dk, dv]


perp = lambda d: [e for e in DD if np.dot(e, d) == 0]
ax = lambda d: [abs(v) for v in d].index(1)


RES = {}


def residue(dk, dv):
    """最後の衝突の一覧を、位置の余り (mod 15)^3 で引けるようにする"""
    if (dk, dv) not in RES:
        L = LK(dk, dv); r = (L[:, 1:4] % 15) @ [225, 15, 1]; o = np.argsort(r); RES[dk, dv] = (o, np.searchsorted(r[o], np.arange(3376)))
    return RES[dk, dv]


def chains(rng, a, b, n, wa, wb, shifts=(0,), M=60000, kmax=200, cap=100, tries=1, stop=None, turn=False):
    """列 a（wa の範囲の場所から）→ 中継 n 台 → 列 b を wb の範囲の場所で消す、の解を次々に返す：([中継の列], ka, kb, m, 長さ)
    衝突の種類は、位置の余りが合うものを表で引く。長さは連立方程式を解き、余る自由度は無作為に選ぶ。"""
    if turn:                                                                # 続く 3 本の軸がいつも違う（x, y, z を順に回る）道だけ
        x, y = ax(a[0]), ax(b[0]); E = np.eye(3, dtype=int)
        tup = [tuple(tuple(int(v) for v in s * E[(x + w * (i + 1)) % 3]) for i, s in enumerate(sg)) for w in (1, 2) if (x + w * (n + 1)) % 3 == y for sg in itertools.product((1, -1), repeat=n)]
    else:
        tup = [t for t in itertools.product(DD, repeat=n) if all(np.dot(u, v) == 0 for u, v in zip((a[0],) + t, t + (b[0],)))]
    lo = np.array([wa[0]] + [5] * n + [wb[0]]); hi = np.array([wa[1]] + [kmax] * n + [wb[1]]); nv = n + 2
    for _ in range(tries):
        for c in rng.permutation(len(tup)):
            if stop and stop():                                             # 時間切れ（呼ぶ側が決める）
                return
            ds = [a[0], *tup[c]]; A = np.c_[np.array(ds + [tuple(-v for v in b[0])]), [1] * (n + 1) + [-1]].T.astype(float); rk = np.linalg.matrix_rank(A)
            piv = next(list(q) for q in itertools.combinations(rng.permutation(nv).tolist(), rk) if np.linalg.matrix_rank(A[:, list(q)]) == rk); fr = [i for i in range(nv) if i not in piv]
            LL = [LK(ds[i], ds[i + 1]) for i in range(n)] + [LK(ds[n], b[0])]; ix = [rng.integers(len(L), size=M) for L in LL[:-1]]
            tot = sum(L[i][:, :4] for L, i in zip(LL, ix)); B0 = np.asarray(b[2]) - np.asarray(a[2]); o, st = residue(ds[n], b[0])
            r = ((B0 - tot[:, 1:]) % 15) @ [225, 15, 1]; ct = st[r + 1] - st[r]; g = np.flatnonzero(ct); last = o[st[r[g]] + rng.integers(0, ct[g])]
            tt = tot[g] + LL[-1][last][:, :4]; dq = (B0 - tt[:, 1:]) // 15; pinv = np.linalg.pinv(A[:, piv]); seen = 0
            for m in (rng.permutation(shifts)[:12] if len(shifts) > 12 else shifts):
                t = b[1] + GP * int(m) - a[1] - tt[:, 0]; z = np.flatnonzero(t % P == 0)
                if not len(z):
                    continue
                w = np.repeat(np.c_[dq[z], t[z] // P], 40, 0); z = np.repeat(z, 40); K = np.zeros((len(z), nv), np.int64)
                for i in fr:
                    K[:, i] = rng.integers(lo[i], hi[i], len(z))
                K[:, piv] = np.rint((w - K[:, fr] @ A[:, fr].T) @ pinv.T); ok = (K @ A.T.astype(np.int64) == w).all(1) & (K >= lo).all(1) & (K < hi).all(1); sel = np.flatnonzero(ok)
                for i in rng.permutation(sel)[:cap]:
                    k = K[i]; f = g[z[i]]; ls, cur = [], a
                    for q in range(n):
                        tq = after(cur, LL[q][ix[q][f]], int(k[q])); cur = (ds[q + 1], int(tq[0]), np.asarray(tq[1])); ls.append(cur)
                    tq = after(cur, LL[n][last[z[i]]], int(k[n]))
                    assert int(tq[0]) == b[1] + GP * int(m) + P * int(k[-1]) and np.array_equal(tq[1], np.asarray(b[2]) + 15 * int(k[-1]) * V(*b[0]))
                    yield ls, int(k[0]), int(k[-1]), int(m), [int(v) for v in k[1:-1]]


def clash(A, B, T, same, allow=()):
    """列 A と、T*j（すべての整数 j）ずらした列 B が近づくか。allow：わざとぶつける j"""
    da, db = ax(A[0]), ax(B[0]); D = np.asarray(B[2]) - np.asarray(A[2]); J = np.arange(-30, 31)
    R = D + J[:, None] * T
    if da == db:
        o = [i for i in range(3) if i != da]; bad = (np.abs(R[:, o]) <= GAP).all(1)
        if same:
            bad &= J != 0
    else:
        i = 3 - da - db; bad = np.abs(R[:, i]) <= GAP
    return any(int(j) not in allow for j in J[bad])


class Plan:
    def __init__(self, T):
        self.T, self.L, self.kill, self.ev = T, {}, [], {}

    def add(self, nm, line):
        self.L[nm] = line; self.ev[nm] = []

    def ok(self, new, kills):
        """new の列を足してよいか。kills：(消す列, 消される列, マスのずれ j：消す列は T*j だけずれたマスのもの)"""
        kl = self.kill + kills; LL = {**self.L, **new}
        for a in new:
            for b in LL:
                al = {-j for k, v, j in [(x[0], x[1], x[2]) for x in kl] if (k, v) == (a, b)} | {j for k, v, j in [(x[0], x[1], x[2]) for x in kl] if (k, v) == (b, a)}
                if clash(LL[a], LL[b], self.T, a == b, al):
                    return False
        return True


def place(line, t0):
    """この列の、時刻 t0 ごろに基準位置 (τ の場所) を通る枠から撃ち始める銃：(芯のセル, 最初の枠)"""
    d, tau, q = line; s0 = int(np.ceil((t0 - tau) / GP)); tau = tau + GP * s0; u, ph = divmod(120 - tau, P); core, pos = LIB[ph]
    m = next(m for m in OR if tuple(m @ V(*Z)) == tuple(d)); return core @ m.T + u * 15 * V(*d) + q - (m @ pos + orient_off(m, Z)), s0


def body_ok(p, t0=200):
    """銃の芯が、ほかの列や芯に近すぎないか"""
    G = {}
    for nm, l in p.L.items():
        k0 = min(p.ev[nm]); c, _ = place((l[0], l[1] + P * k0, np.asarray(l[2]) + 15 * k0 * V(*l[0])), t0); G[nm] = (c.min(0), c.max(0))
    J = np.arange(-40, 41)
    for nm, (lo, hi) in G.items():
        for b, l in p.L.items():
            i = ax(l[0]); o = [v for v in range(3) if v != i]; R = np.asarray(l[2]) + J[:, None] * p.T
            near = ((R[:, o] + 5 >= lo[o] - 14) & (R[:, o] <= hi[o] + 14)).all(1)
            if nm == b:
                near &= J != 0
            if near.any():
                return False
    return True


def solve(seed):
    """S・Nc・W と、r が Nc を消す中継 D を先に置く。マスのずれ T は D の長さから決まる（時刻だけ合わせればよい）"""
    rng = np.random.default_rng(seed); ch = lambda d: perp(d)[rng.integers(4)]; rl = lambda a, b: (lambda L: L[rng.integers(len(L))])(LK(a, b)); sh = lambda l, j: (l[0], l[1], np.asarray(l[2]) + j * T)
    while True:
        S = (Z, 0, V(0, 0, 0)); d = ch(Z); tq = after(S, rl(Z, d), 0); Nc = (d, int(tq[0]), tq[1]); d1 = ch(Z); d2 = ch(d1)
        if np.dot(d2, d):
            continue
        L3 = [rl(Z, d1), rl(d1, d2), rl(d2, d)]; ks, k1, k2 = int(rng.integers(3, 45)), int(rng.integers(6, 45)), int(rng.integers(6, 45)); t = 20 * (ks + k1 + k2) + sum(int(l[0]) for l in L3) - Nc[1]
        if t % P or not 12 <= t // P <= 130:
            continue
        kb = t // P; T = np.asarray(Nc[2]) + 15 * kb * V(*d) - (15 * (ks * V(*Z) + k1 * V(*d1) + k2 * V(*d2)) + sum(l[1:4] for l in L3))
        if (np.abs(T) < TMIN).any() or (np.abs(T) > 3 * TMIN).any():
            continue
        d3 = DD[rng.integers(6)]; n1 = int(np.abs(T).sum()) // 15
        W = (d3, P * int(rng.integers(n1, 2 * n1)) + int(rng.integers(20)), 15 * rng.integers(-n1 // 2, n1 // 2 + 1, 3) + rng.integers(15, size=3)); p = Plan(T)
        S1 = sh(S, 1); tq = after(S1, L3[0], ks); D1 = (d1, int(tq[0]), tq[1]); tq = after(D1, L3[1], k1); D2 = (d2, int(tq[0]), tq[1])
        k = [("S", "Nc", 0), ("S", "D1", 1), ("D1", "D2", 0), ("D2", "Nc", 0)]; LL = dict(S=S, Nc=Nc, W=W, D1=D1, D2=D2)
        if p.ok(LL, k):
            break
        if time.time() > 1e18:
            return seed, 0, None
    for x, l in LL.items():
        p.add(x, l)
    p.kill = k; p.ev.update(S=[0, ks], Nc=[0, kb], W=[], D1=[0, k1], D2=[0, k2]); stage = 2; r = (ks, kb, 0)

    def step(nm, src, dst, j, n, wa, wb, shifts=(0,), tries=3):
        nonlocal p
        a, b = sh(p.L[src], j), p.L[dst]
        for ls, ka, kb, m, ks in chains(rng, a, b, n, wa, wb, shifts, tries=tries):
            if any(abs(ka - e) < 3 for e in p.ev[src]) or any(abs(kb - e) < 3 for e in p.ev[dst]):
                continue
            nms = [f"{nm}{i + 1}" for i in range(n)]; kl = [(src, nms[0], j)] + [(nms[i], nms[i + 1], 0) for i in range(n - 1)] + [(nms[-1], dst, 0)]
            if not p.ok(dict(zip(nms, ls)), kl):
                continue
            if any(clash(ls[u], ls[v], T, False, {0} if v == u + 1 else ()) for u in range(n) for v in range(u + 1, n)):
                continue
            for i, (x, l) in enumerate(zip(nms, ls)):
                p.add(x, l); p.ev[x] = [0, ks[i]]
            p.kill += kl; p.ev[src].append(ka); p.ev[dst].append(kb); return ka, kb, m
        return None
    for nm, j in (("E", 1), ("F", -1), ("G", 0)):                          # ¬r, ¬l, ¬c が W を消す
        if not step(nm, "S", "W", j, 3, (3, 90), (-90, 90)):
            return seed, stage, None
        stage += 1
    w = max(p.ev["W"]); r2 = step("C", "W", "S", 0, 2, (w + 3, w + 60), (-130, -3), tuple(range(15, 200)))
    if not r2:
        return seed, stage, None
    KK = r2[2]; stage += 1                                                 # 枠のずれ：S の枠 s+K を消す
    if not step("A", "Nc", "S", 0, 2, (r[1] + 3, r[1] + 200), (-200, -3), (KK,)):
        return seed, stage, None
    stage += 1
    if not body_ok(p):
        return seed, stage, None
    return seed, stage + 1, dict(T=T.tolist(), K=KK, L={k: [list(v[0]), int(v[1]), [int(x) for x in v[2]]] for k, v in p.L.items()}, kill=p.kill, ev=p.ev)


def _with(p, nm, l):
    q = Plan(p.T); q.L = {**p.L, nm: l}; return q


if __name__ == "__main__":
    o = sys.argv[1]; lim = float(sys.argv[2]) if len(sys.argv) > 2 else 600; t0 = time.time(); cnt = {}; out = []
    with Pool(10, init, (o,)) as pool:
        for seed, st, r in pool.imap_unordered(solve, itertools.count(int(os.environ.get("SEED", 0))) if False else range(int(os.environ.get("SEED", 0)), 10**6)):
            cnt[st] = cnt.get(st, 0) + 1
            if r:
                r["seed"] = seed; out.append(r); json.dump(out, open(os.path.join(o, f"r110_plans{TMIN}.json"), "w")); None
            if len(out) >= int(os.environ.get("NSOL", 5)) or time.time() - t0 > lim:
                pool.terminate(); break
    print("段階ごとの数", dict(sorted(cnt.items())), "解", len(out), round(time.time() - t0), "秒")
