"""3,6/5 の銃が出す宇宙船（周期 20、15 マス）で論理回路を作る。

段 1（GPU）: 2 隻が直角にぶつかる場合を総当たりし、両方とも何も残さず消える衝突（対消滅）を探す。
段 2（CPU）: 対消滅 1 つと銃だけで NOT・NOR・AND・OR を組み、端のない空間で真理値表を確かめる。

回路: 銃 G の列（+x）が、+z へ進む入力の列（レーン）を順に横切る。ぶつかると両方消える。
  NOT A = A を横切ったあとの G ／ NOR = A, B を横切ったあとの G
  AND   = 先に B、次に A を横切るとき、A のレーンの出力（B があると G が先に消え、A は通れる）
  OR    = A, B のあとに、もう 1 つの銃 C の列を横切るとき、C のレーンの出力

usage: python logic36.py OUTDIR [--limit N] [--stage 1|2|12]
"""
import argparse
import itertools
import json
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import ship_info  # noqa: E402

P, D, GP = 20, 15, 48      # 宇宙船の周期、1 周期の移動、銃の周期
OFF = 1 << 20
NB = np.array([d for d in itertools.product((-1, 0, 1), repeat=3) if d != (0, 0, 0)], np.int64)


def key(c):
    """セルの番号。座標は ±OFF（約 105 万）の内側だけ。外だと桁があふれて黙って誤るので、必ず止める（端に 1000 マスの余裕）"""
    if len(c) and max(-int(c.min()), int(c.max())) > OFF - 1000:
        raise OverflowError(f"座標が大きすぎる：{int(c.min())} 〜 {int(c.max())}")
    return ((c[:, 0] + OFF) << 42) | ((c[:, 1] + OFF) << 21) | (c[:, 2] + OFF)


NBK = (NB[:, 0] << 42) + (NB[:, 1] << 21) + NB[:, 2]


def unkey(k):
    m = (1 << 21) - 1
    return np.stack([(k >> 42) - OFF, ((k >> 21) & m) - OFF, (k & m) - OFF], 1)


def stepk(k):
    """端のない空間で 1 世代（k は並べたセルの鍵）。生存 3,6、誕生 5"""
    if len(k) == 0:
        return k
    u, n = np.unique((k[:, None] + NBK[None]).ravel(), return_counts=True)
    live = np.isin(u, k, assume_unique=True)
    return u[(live & ((n == 3) | (n == 6))) | (~live & (n == 5))]


def run(c, t):
    k = np.sort(key(np.asarray(c, np.int64)))
    for _ in range(t):
        k = stepk(k)
    return unkey(k)


def load(name):
    return np.array(sorted(ship_info.parse_rle3(open(os.path.join(HERE, "runs", name), encoding="utf-8").read())), np.int64)


def orients():
    out = []
    for pm in itertools.permutations(range(3)):
        for sg in itertools.product((1, -1), repeat=3):
            m = np.zeros((3, 3), np.int64)
            for i in range(3):
                m[i, pm[i]] = sg[i]
            out.append(m)
    return out


def canon(c):
    return np.sort(key(c - c.min(0))).tobytes()


class Ship:
    """frames[φ]：位相 φ のセル（位相 0 の最小の角が原点）。dir：進む向き"""

    def __init__(self, frames, d):
        self.frames, self.dir = frames, np.asarray(d)

    def at(self, t):
        q, r = divmod(int(t), P)
        return self.frames[r] + q * D * self.dir


def rolls(direction):
    """direction へ進む向きの宇宙船（進む軸のまわりに回したもの。同じ形は 1 つにする）"""
    c = load("ship_3-6-5_p20_3c4.rle3")
    fr = [c]
    for _ in range(P):
        fr.append(run(fr[-1], 1))
    dv = fr[P].min(0) - fr[0].min(0)
    assert np.abs(dv).sum() == D and canon(fr[P]) == canon(fr[0])
    out, seen = [], set()
    for m in orients():
        if tuple(m @ dv // D) != tuple(direction):
            continue
        f = [x @ m.T for x in fr[:P]]
        o = f[0].min(0); f = [x - o for x in f]
        k = canon(f[0])
        if k not in seen:
            seen.add(k); out.append(Ship(f, direction))
    return out


X, Z = (1, 0, 0), (0, 0, 1)


# ---------- 段 1 ----------
def seeds(gs, bs, box):
    """ぶつかる組（G は時刻 0 で位相 0・原点、B は位相 b・位置 p）と、離れている開始時刻 t0"""
    T = np.arange(-160, 161)
    bb = lambda s, ts: (np.array([s.at(t).min(0) for t in ts]), np.array([s.at(t).max(0) for t in ts]))
    py, px, pz = np.arange(-14, 15), np.arange(-7, 8), np.arange(-60, 61)
    p = np.stack(np.meshgrid(px, py, pz, indexing="ij"), -1).reshape(-1, 3)
    for gi, g in enumerate(gs):
        glo, ghi = bb(g, T)
        for bi, b in enumerate(bs):
            for ph in range(P):
                blo, bhi = bb(b, T + ph)
                for q in np.array_split(p, 8):
                    lo = blo[None] + q[:, None]; hi = bhi[None] + q[:, None]
                    gap = np.maximum(lo - ghi[None] - 1, glo[None] - hi - 1).max(-1)      # 間の空きマス
                    hit = gap.min(1) <= 1
                    i0 = np.argmax(gap < 3, 1) - 1
                    ok = hit & (i0 >= 0)
                    for j in np.nonzero(ok)[0]:
                        i = i0[j]
                        a, z = np.minimum(glo[i], lo[j, i]), np.maximum(ghi[i], hi[j, i])
                        if (z - a + 1 > box - 4).any():
                            continue
                        yield gi, bi, ph, *q[j], T[i], *((box - (z - a + 1)) // 2 - a)


def stage1(a, gs, bs):
    import gungpu
    t0 = time.time(); box = 64
    S = np.array(list(seeds(gs, bs, box)), np.int64).reshape(-1, 10)
    np.random.default_rng(1).shuffle(S)
    total = len(S)
    if a.limit:
        S = S[:a.limit]
    print(f"衝突の組 {total:,}（試す {len(S):,}）、列挙 {time.time() - t0:.0f} 秒", flush=True)
    lists, base = [], []
    for s in gs + bs:
        for f in s.frames:
            base.append(f.min(0)); lists.append(f - f.min(0))
    base = np.array(base); ng = len(gs)

    def desc(r):
        gi, bi, ph, t = r[:, 0], r[:, 1], r[:, 2], r[:, 6]
        p, o = r[:, 3:6], r[:, 7:10]
        la, lb = gi * P + t % P, (ng + bi) * P + (t + ph) % P
        pa = base[la] + (t // P * D)[:, None] * np.array(X) + o
        pb = base[lb] + ((t + ph) // P * D)[:, None] * np.array(Z) + o + p
        return np.concatenate([la[:, None], pa, lb[:, None], pb], 1).astype(np.int32)

    K = gungpu.Kernels("3,6/5", box, box, 64)
    b = gungpu.Batch(K, a.batch, 128, 8, 48, 2, 400); b.track = True; b.set_lists(lists)
    cur = np.full(a.batch, -1); nxt = 0; cnt = {"vanish": 0, "empty_out": 0, "settled": 0, "other": 0}; win = []

    def give(sl):
        nonlocal nxt
        n = min(len(sl), len(S) - nxt)
        if n:
            b.place(sl[:n], desc(S[nxt:nxt + n])); cur[sl[:n]] = np.arange(nxt, nxt + n); nxt += n
        if n < len(sl):
            b.place(sl[n:], np.full((len(sl) - n, 8), -1, np.int32)); cur[sl[n:]] = -1
    give(np.arange(a.batch)); b.run_chunk(); t1 = time.time()
    while (cur >= 0).any():
        st, _, _ = b.wait(); kt, _, _ = b.tracked(); fin = st != 0
        for s in np.nonzero(fin & (cur >= 0))[0]:
            if st[s] == gungpu.ST_EMPTY:
                if kt[s] == 0:
                    cnt["vanish"] += 1; win.append(int(cur[s]))
                else:
                    cnt["empty_out"] += 1
            else:
                cnt["settled" if st[s] not in (gungpu.ST_CAND, gungpu.ST_LONG) else "other"] += 1
        give(np.nonzero(fin)[0]); b.run_chunk()
    print(f"GPU {time.time() - t1:.0f} 秒 {cnt}", flush=True)
    res = []
    for w in win[:20000]:
        gi, bi, ph, *p = S[w, :6].tolist(); t = int(S[w, 6])
        k = np.sort(key(np.concatenate([gs[gi].at(t), bs[bi].at(t + ph) + p])))
        n = 0
        while len(k) and n < 420:
            k = stepk(k); n += 1
        if len(k) == 0:
            res.append({"g": gi, "b": bi, "phase": ph, "p": p, "t0": t, "gens": n})
        if len(res) >= 3000:
            break
    res.sort(key=lambda r: r["gens"])
    json.dump({"total": total, "tried": len(S), "count": cnt, "checked": len(res), "vanish": res},
              open(os.path.join(a.out, "collisions.json"), "w"))
    print(f"CPU でも対消滅 {len(res)}（GPU の {min(len(win), 20000)} 個から、3000 個まで）。最短 {[r['gens'] for r in res[:5]]} 世代", flush=True)


# ---------- 段 2 ----------
def slab(c, ax, sgn, start):
    """中心から sgn の向きに start 以上離れた、最初の 3 マス以上の空き（座標）"""
    v = set((c[:, ax] * sgn).tolist()); x = start
    while any(x + i in v for i in range(3)):
        x += 1
    return x


def source(ship, target, gun):
    """target(t, s)：時刻 t の枠 s の宇宙船のセル。時刻 0 に置くと、その列を出す銃のセルを返す"""
    ax = int(np.argmax(np.abs(ship.dir))); sg = int(ship.dir[ax])
    for m in orients():
        g = gun @ m.T
        ctr = (g.min(0) + g.max(0)) // 2; g = g - ctr
        s0 = run(g, 480)
        if (s0.max(0) - s0.min(0)).argmax() != ax:
            continue
        for c in range(GP):
            st = run(s0, c)
            hi, lo = slab(st, ax, 1, 14), slab(st, ax, -1, 14)
            core = st[(st[:, ax] < hi) & (st[:, ax] > -lo)]
            u = 120
            far = run(core, u); v = far[:, ax] * sg
            # いちばん先を行く 1 隻を切り出す
            top = v.max(); w = top
            vs = set(v.tolist())
            while any(w - i in vs for i in range(1, 5)):
                w -= next(i for i in range(1, 5) if w - i in vs)
            one = far[v >= w]
            for s in range(-5, 1):
                tg = target(u, s)
                if len(tg) == len(one) and canon(tg) == canon(one):
                    return core + (tg.min(0) - one.min(0)), s
    return None


def stage2(a, gs, bs):
    J = json.load(open(os.path.join(a.out, "collisions.json")))
    gun = load("gun_3-6-5_p48_min58.rle3"); A, Bb = [0, 0, 1, 1], [0, 1, 0, 1]
    T0, KL = 520, 4                                  # G が最初のレーンに着く時刻、レーンの間隔（15 × KL マス）
    for rank, r in enumerate(J["vanish"][:a.tries]):
        g, b = gs[r["g"]], bs[r["b"]]; p = np.array(r["p"])
        Gl = lambda t, s: g.at(t - T0 - GP * s)
        Ln = lambda j: (lambda t, s: b.at(t - T0 - GP * s - P * KL * j + r["phase"]) + p + np.array(X) * D * KL * j)
        sG = source(g, Gl, gun)
        sC = source(b, Ln(2), gun)
        if sG is None or sC is None:
            print(f"候補 {rank}: 銃の列を合わせられない", flush=True); continue
        bits = lambda j, v: [Ln(j)(0, s) for s in range(4) if v[s]]
        T = T0 + P * KL * 2 + GP * 3 + 120
        gates = {"NOT": ([sG[0]] + bits(0, A), Gl, [1 - x for x in A]),
                 "NOR": ([sG[0]] + bits(0, A) + bits(1, Bb), Gl, [1 - (x | y) for x, y in zip(A, Bb)]),
                 "AND": ([sG[0]] + bits(0, Bb) + bits(1, A), Ln(1), [x & y for x, y in zip(A, Bb)]),
                 "OR": ([sG[0], sC[0]] + bits(0, A) + bits(1, Bb), Ln(2), [x | y for x, y in zip(A, Bb)])}
        out, allok = {}, True
        for name, (parts, line, want) in gates.items():
            cells = np.unique(np.concatenate(parts), axis=0)
            assert len(cells) == sum(map(len, parts)), "部品が重なった"
            end = run(cells, T); ks = key(end); got = []
            for s in range(4):
                e = line(T, s); ax = int(np.argmax(np.abs(line(T, 0).mean(0) - line(T - 100, 0).mean(0))))
                lo, hi = e.min(0) - 6, e.max(0) + 6
                box = end[np.all((end >= lo) & (end <= hi), 1)]
                got.append(0 if len(box) == 0 else 1 if np.array_equal(np.sort(key(box)), np.sort(key(e))) else -1)
            ok = got == want; allok &= ok
            out[name] = {"want": want, "got": got, "ok": ok, "cells": len(cells)}
            np.save(os.path.join(a.out, f"gate_{name}.npy"), cells)
        print(f"候補 {rank}（{r['gens']} 世代で消える）: " + "  ".join(f"{n} {'OK' if o['ok'] else 'NG'} {o['got']}" for n, o in out.items()), flush=True)
        if allok:
            json.dump({"A": A, "B": Bb, "T": T, "collision": r, "gates": out}, open(os.path.join(a.out, "gates.json"), "w"), indent=1)
            print("★ NOT・NOR・AND・OR がすべて真理値表どおり", flush=True)
            return
    print("回路はできなかった", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("out"); ap.add_argument("--limit", type=int, default=0); ap.add_argument("--batch", type=int, default=8192)
    ap.add_argument("--stage", default="12"); ap.add_argument("--tries", type=int, default=10)
    a = ap.parse_args(); os.makedirs(a.out, exist_ok=True)
    gs, bs = rolls(X), rolls(Z)
    print(f"宇宙船の向き {len(gs)} × {len(bs)}", flush=True)
    if "1" in a.stage:
        stage1(a, gs, bs)
    if "2" in a.stage:
        stage2(a, gs, bs)
