"""3,6/5 の銃と「片方だけ無傷で残る衝突」で、信号を分ける・曲げる・記憶する部品を組み、端のない空間で確かめる。

列 (d, τ, q)：枠 s の宇宙船が時刻 t に Ship_d.at(t - τ - 48 s) + q にいる。(τ+20, q+15d) は同じ列。
衝突の種類ごとに「消す側の列 → 消される側の列」の差が決まるので、それをつないで配線する。

usage: python logic36_circuit.py PASS.json OUTDIR      （PASS.json は logic36_parts.py pass の出力）
"""
import json
import os
import pickle
import sys
from multiprocessing import Pool

import numpy as np

from logic36 import GP, P, X, Z, key, load, orients, rolls, run, slab, stepk, unkey

V = lambda *a: np.array(a, np.int64)
DD = [X, (-1, 0, 0), (0, 1, 0), (0, -1, 0), Z, (0, 0, -1)]
SH = {d: rolls(d)[0] for d in DD}
OR = orients()


def real(r):
    """GPU で見つけた組が、端のない空間でも 1 隻だけになるか"""
    kind, ph, px, py, pz, t, dt, dp, d, fp, pos, T = r
    k = np.sort(key(np.concatenate([SH[X].at(t), SH[Z].at(t + ph) + [px, py, pz]])))
    for _ in range(T - t):
        k = stepk(k)
    return np.array_equal(k, np.sort(key(SH[tuple(d)].frames[fp] + pos)))


def stream_ok(r):
    """48 世代おきの列のままでも（隣の枠にかすらずに）、消す側の宇宙船がある枠だけが消えるか"""
    bits = (1, 1, 0, 1, 0, 0, 1); ph, p, t0 = r[1], V(*r[2:5]), r[5]; n = len(bits); T = t0 + GP * n + 60
    line = {"G": lambda t, s: SH[X].at(t - GP * s), "B": lambda t, s: SH[Z].at(t + ph - GP * s) + p}
    kb = {"G": bits, "B": [1] * n} if r[0] == "G" else {"B": bits, "G": [1] * n}
    k = np.sort(key(np.concatenate([line[c](t0, s) for c in "GB" for s in range(n) if kb[c][s]])))
    for _ in range(T - t0):
        k = stepk(k)
    vic = "B" if r[0] == "G" else "G"
    want = [line[r[0]](T, s) for s in range(n) if bits[s]] + [line[vic](T, s) for s in range(n) if not bits[s]]
    return np.array_equal(k, np.sort(key(np.concatenate(want))))


def orient_off(m, d):
    return (SH[d].frames[0] @ m.T).min(0)


def links(types, dk, dv):
    """消す側の向き dk、消される側の向き dv のときの (Δτ, Δq, 衝突の時刻, 種類) の一覧"""
    out = []
    for m in OR:
        for kind, a, b in (("G", X, Z), ("B", Z, X)):
            if tuple(m @ V(*a)) != dk or tuple(m @ V(*b)) != dv:
                continue
            oa, ob = orient_off(m, a), orient_off(m, b)
            for i, r in enumerate(types):
                if r[0] != kind:
                    continue
                ph, p, t = r[1], m @ V(*r[2:5]), r[5]
                if kind == "G":
                    out.append((-ph, *(p + ob - oa), t, i))
                else:
                    out.append((ph, *(-p + ob - oa), t + ph, i))
    return np.array(out, np.int64)


def gunlib(cache):
    """+z へ撃つ銃の芯：位相 φ ごとに (芯のセル, 120 世代後にいちばん先の宇宙船がいる位置)"""
    if os.path.exists(cache):
        return pickle.load(open(cache, "rb"))
    g = load("gun_3-6-5_p48_min58.rle3"); g = g - (g.min(0) + g.max(0)) // 2
    s = run(g, 480); ax = int((s.max(0) - s.min(0)).argmax())
    m = next(m for m in OR if m[2, ax] == 1); g = g @ m.T; s = run(g, 480); lib = {}
    from logic36 import canon
    tab = {canon(f): (i, f.min(0)) for i, f in enumerate(SH[Z].frames)}
    for c in range(GP):
        st = run(s, c); hi, lo = slab(st, 2, 1, 14), slab(st, 2, -1, 14)
        core = st[(st[:, 2] < hi) & (st[:, 2] > -lo)]; far = run(core, 120); z = far[:, 2]; vs = set(z.tolist()); w = int(z.max())
        while any(w - i in vs for i in range(1, 10)):
            w -= next(i for i in range(1, 10) if w - i in vs)
        one = far[z >= w]; r = tab.get(canon(one))
        if r and (r[0] not in lib or len(core) < len(lib[r[0]][0])):
            lib[r[0]] = (core, one.min(0) - r[1])
    pickle.dump(lib, open(cache, "wb")); return lib


def norm_line(d, tau, q, tref):
    """同じ列のまま、枠 0 の時刻を tref から 48 世代以内にする"""
    return d, int(tau + GP * np.floor_divide(tref - tau, GP)), np.asarray(q)


class Circuit:
    def __init__(self, lib):
        self.lib, self.parts = lib, []

    def cells_at(self, line, t, s=0):
        d, tau, q = line
        return SH[d].at(t - tau - GP * s) + q

    def gun(self, line):
        """枠 0 の宇宙船がいちばん先になる銃を置く（時刻 0 に置く形）"""
        d, tau, q = line; u, ph = divmod(120 - tau, P); core, pos = self.lib[ph]
        m = next(m for m in OR if tuple(m @ V(*Z)) == d)
        want = u * 15 * V(*d) + q                                    # 時刻 120 の枠 0 の宇宙船の基準位置
        self.parts.append(core @ m.T + want - (m @ pos + orient_off(m, Z)))

    def ships(self, line, slots):
        for s in slots:
            self.parts.append(self.cells_at(line, 0, s))

    def start(self):
        c = np.concatenate(self.parts); u = np.unique(c, axis=0)
        assert len(u) == len(c), "部品が重なった"
        return u

    def bit(self, cells, line, t, s):
        e = self.cells_at(line, t, s); lo, hi = e.min(0) - 5, e.max(0) + 5
        b = cells[np.all((cells >= lo) & (cells <= hi), 1)]
        return 0 if len(b) == 0 else 1 if len(b) == len(e) and np.array_equal(np.sort(key(b)), np.sort(key(e))) else -1


def after(line, L, k):
    """line が、衝突 L で消す相手の列（line の上で 15k マス先でぶつける）"""
    d, tau, q = line
    return tau + P * k + L[0], q + 15 * k * V(*d) + L[1:4]


def before(line, L, k, dk):
    """line を消す側の列（line の上で 15k マス先でぶつかる）"""
    d, tau, q = line
    return dk, tau + P * k - L[0], q + 15 * k * V(*d) - L[1:4]


def fan_turn(types, lib, out):
    """入力 A（+z）を 3 本に分け（¬A が 3 本、A も残る）、1 本目をもう 1 度 NOT して -y 向きの A にする"""
    A = [1, 0, 1, 1, 0, 0, 1, 0]; T0 = 420
    C = Circuit(lib); a = norm_line(Z, T0, V(0, 0, 0), T0); C.ships(a, [s for s in range(8) if A[s]])
    Ls = links(types, Z, X); g = []
    for j, k in enumerate((0, 4, 8)):
        t, q = after(a, Ls[j], k); g.append((X, int(t), q)); C.gun(g[-1])
    L2 = links(types, X, (0, -1, 0))[0]; t, q = after(g[0], L2, 6); n = ((0, -1, 0), int(t), q); C.gun(n)
    c0 = C.start(); T = T0 + 20 * 14 + GP * 7 + 100; e = run(c0, T)
    nA = [1 - x for x in A]
    res = {"A（通り抜け）": ([C.bit(e, a, T, s) for s in range(8)], A)}
    for j in (1, 2):
        res[f"¬A の写し {j + 1}"] = ([C.bit(e, g[j], T, s) for s in range(8)], nA)
    res["曲げた A（-y 向き）"] = ([C.bit(e, n, T, s) for s in range(8)], A)
    for k, (got, want) in res.items():
        print("OK" if got == want else "NG", k, got, flush=True)
    np.save(os.path.join(out, "fan_turn.npy"), c0); print("分ける・曲げる回路", len(c0), "セル、大きさ", (np.ptp(c0, axis=0) + 1).tolist(), flush=True)


def latch(types, lib, out, tries=6):
    """4 本の銃の列の輪（列 i が列 i+1 を消す）。S は列 1、R は列 2 を消す。出力は列 4"""
    ds = [X, Z, (-1, 0, 0), (0, 0, -1)]; LL = [links(types, ds[i], ds[(i + 1) % 4]) for i in range(4)]
    rng = np.random.default_rng(1); sol = []
    for _ in range(60):
        ix = [rng.integers(len(L), size=400000) for L in LL]; tot = sum(L[i][:, :4] for L, i in zip(LL, ix))
        ok = np.nonzero((tot[:, 2] == 0) & (tot[:, 1] % 15 == 0) & (tot[:, 3] % 15 == 0))[0]
        for j in ok:
            ax, az, at = tot[j, 1] // 15, tot[j, 3] // 15, tot[j, 0]
            for k2 in range(3, 8):
                for k3 in range(3, 8):
                    k4 = k2 + az; m = -k3 + ax                       # 列 1 の上で 4 にぶつかられる場所が m、2 にぶつかる場所が 0
                    if k4 >= 3 and m <= -3 and (P * (k2 + k3 + k4 - m) + at) % GP == 0:
                        sol.append((int(k2 + k3 + k4 - m), k2, k3, int(k4), int(m), [int(i[j]) for i in ix]))
        if len(sol) > 200:
            break
    sol.sort(key=lambda s: s[0]); print("輪の解", len(sol), "最短", sol[0][:5] if sol else None, flush=True)
    for n, (_, k2, k3, k4, m, ix) in enumerate(sol[:tries]):
        L = [LL[i][ix[i]] for i in range(4)]; l1 = (X, 0, V(0, 0, 0)); ln = [l1]
        for i, k in enumerate((0, k2, k3)):
            t, q = after(ln[-1], L[i], k); ln.append((ds[i + 1], int(t), q))
        t, q = after(ln[3], L[3], k4); N = (int(t) - P * m) / GP       # 一周の枠の数
        assert N == int(N) and np.array_equal(q, 15 * m * V(*X)); N = int(N)
        T0 = 420; C = Circuit(lib); up = [m, 0, 0, 0]                   # 各列で最初にぶつかる場所（k）
        for i, l in enumerate(ln):
            C.gun(norm_line(l[0], l[1], l[2], T0 + P * (-up[i] + 4)))
        Y = (0, -1, 0); s1 = before(ln[0], links(types, Y, X)[0], m - 3, Y); r2 = before(ln[1], links(types, Y, Z)[0], -3, Y)
        plan = [("S", s1, 900), ("R", r2, 900 + GP * 5 * N), ("S", s1, 900 + GP * 10 * N), ("R", r2, 900 + GP * 15 * N)]
        for _, l, t0 in plan:
            l = norm_line(*l, t0); C.ships(l, range(N))
        try:
            c0 = C.start()
        except AssertionError as e:
            print(n, e, flush=True); continue
        T = 900 + GP * 20 * N; k = np.sort(key(c0)); bits = []
        for t in range(1, T + 1):
            k = stepk(k)
            if t % GP == 0:
                c = unkey(k)
                if t % (GP * 4) == 0:                                 # 遠くへ飛び去ったものを消す（S・R の来る +y 側は残す）
                    c = c[(np.abs(c[:, [0, 2]]).max(1) < 420) & (c[:, 1] > -300)]; k = np.sort(key(c))
                l = ln[3]; s = (t - l[1] - P * (k4 + 5)) // GP         # 列 4 が列 1 を横切って 75 マス先の枠
                bits.append((t, C.bit(c, l, t, int(s))))
        seg = []
        for i, (nm, _, t0) in enumerate(plan):                         # 書き込みのあと、落ち着いてから次の書き込みまで
            seg.append([b for t, b in bits if t0 + GP * 2 * N + 250 <= t < t0 + GP * 5 * N])
        good = all(len(g) and set(g) == {1 if p[0] == "S" else 0} for g, p in zip(seg, plan))
        print(f"輪 {n}: 一周 {N} 枠（{N * GP} 世代）", "OK" if good else "NG", [(p[0], "".join("x" if b < 0 else str(b) for b in g)) for p, g in zip(plan, seg)], flush=True)
        if good:
            np.save(os.path.join(out, "latch.npy"), c0)
            json.dump({"N": N, "lines": [(l[0], l[1], l[2].tolist()) for l in ln], "plan": [(p[0], p[2]) for p in plan], "T": T}, open(os.path.join(out, "latch.json"), "w"))
            print("★ 1 ビットの記憶ができた。", len(c0), "セル（書き込みの宇宙船を含む）、大きさ", (np.ptp(c0, axis=0) + 1).tolist(), flush=True); return


if __name__ == "__main__":
    src, out = sys.argv[1:3]; os.makedirs(out, exist_ok=True); f = os.path.join(out, "kills.json")
    if not os.path.exists(f):
        R = [r for r in json.load(open(src)) if r[0] in "GB"]; rng = np.random.default_rng(2)
        R = [R[i] for i in rng.permutation(len(R))[:3000]]
        with Pool(6) as p:
            R = [r for r, o in zip(R, p.map(real, R, 50)) if o]; n = len(R)
            R = [r for r, o in zip(R, p.map(stream_ok, R, 20)) if o]
        print("本物", n, "列でも働く", len(R), flush=True); json.dump(R, open(f, "w"))
    types = json.load(open(f)); lib = gunlib(os.path.join(out, "gunlib.pkl"))
    print("使える衝突", len(types), "銃の位相", len(lib), flush=True)
    fan_turn(types, lib, out); latch(types, lib, out)
