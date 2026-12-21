"""3,6/5：±1 の部品を、本物の銃 2 台（58 セル、周期 48）と、使わない枠を消す門の列 2 本で動かす。門とずらす列の宇宙船は、決まった枠に直接置く。
usage: python -X utf8 logic36_module2.py DIR [秒]"""
import collections
import json
import os
import pickle
import sys
import time
from multiprocessing import Pool

import numpy as np

import logic36_r110 as R
from logic36 import P, Z
from logic36_circuit import SH, V
from logic36_module import LAT, Mod, run, same

KA, KB0 = -62, -72; HX = ((1, 0, 0), (-1, 0, 0))


def at(l, k):
    """列 l=(τ,q) を k×15 マス先から見た同じ列"""
    return (Z, int(l[0] + P * k), l[1] + 15 * k * V(*Z))


def guns(M, kb, T0):
    a, sa = R.place(at(M.lane[0], KA), T0); b, sb = R.place(at(M.lane[1], kb), T0); return a, sa, b, sb


def streams_ok(M, kb, T=900):
    """2 台の銃だけで、どちらの上向きの列も乱れないか（時刻 T に z > 15KA+120 にある宇宙船が、予定の場所とぴったり同じか）"""
    a, sa, b, sb = guns(M, kb, 0); u = np.concatenate([a, b])
    if len(np.unique(u, axis=0)) != len(u):
        return False
    z0 = 15 * KA + 120
    for t in (T, T + 480):
        e = run(u, t); w = []
        for l, s0 in ((0, sa), (1, sb)):
            s = s0
            while True:
                c = SH[Z].at(t - M.lane[l][0] - 48 * s) + M.lane[l][1]
                if c[:, 2].max() < z0:
                    break
                w.append(c); s += 1
        w = np.concatenate(w)
        if not same(e[e[:, 2] >= z0], w[w[:, 2] >= z0]):
            return False
    return True


def gate(M, l, rng, k):
    """線 l を z = 15k で消す列（±x 向き）"""
    d = HX[rng.integers(2)]; B = R.LK(d, Z); L = B[rng.integers(len(B))]; t, q = at(M.lane[l], k)[1:]; j = int(np.dot(q - L[1:4], d)) // 15
    return d, int(t - L[0]), q - L[1:4]


def board(M, G, kb, ops, gap, T0=0):
    """ops（+1/-1 の並び）を続けて行う盤面。戻り値：セル、終わりの時刻、使った枠"""
    a, sa, b, sb = guns(M, kb, T0); s = max(sa, sb) + 8; use, sac = {}, set(); last = 0
    for o in ops:
        u, c = M.slots(M.D["plus" if o > 0 else "minus"], s, gap); use.update(u); sac |= c; s = max(x[1] for x in list(u) + list(c)) + 3
    c, _ = M.cells(use, sac, T0); n = len(use) + len(sac); X = c[n:]; end = s + 2; on = set(use) | sac; K = [a, b] + X
    for l, s0 in ((0, sa), (1, sb)):
        d, t, q = G[l]; K += [SH[d].at(T0 - t - 48 * s) + q for s in range(s0, end + 30) if (l, s) not in on]
    T1 = int(max(M.arrive(l, x, s) for (l, s), x in use.items())) + 400; return K, T1 - T0, (use, sac, end)


def final_ok(M, e, B, n):
    """静物のまわり（z > -200、横 60 マス以内）に、動いた静物だけがあるか"""
    z = int(B[:, 2].min()); w = e[(np.abs(e[:, :2] - [0, 5]).max(1) < 60) & (e[:, 2] > -120)]; return same(w, B + [0, 0, 15 * n])


def job(a):
    R.init(sys.argv[1]); D, seed, sec = a; rng = np.random.default_rng(seed); t0 = time.process_time(); lib = json.load(open(os.path.join(sys.argv[1], "shiftlib.json"))); B = np.array(D["block"], np.int64); n = collections.Counter(); good = []
    for dt in rng.permutation(48):                                          # 2 台が共存できる時刻のずれと間隔
        for kb in KB0 - rng.permutation(12):
            M = Mod(D, dt, np.random.default_rng(0), lib); n["銃の組"] += 1
            if streams_ok(M, int(kb)):
                good.append((int(dt), int(kb))); n["銃が共存"] += 1
            if time.process_time() - t0 > sec * .35:
                break
        if time.process_time() - t0 > sec * .35 or len(good) >= 6:
            break
    while good and time.process_time() - t0 < sec:
        dt, kb = good[rng.integers(len(good))]; M = Mod(D, dt, rng, lib, int(rng.integers(2, 5))); gap = int(rng.choice([120, 144])); k0 = min(M.kz.values()); n["置き方"] += 1; bad = None
        G = [gate(M, 0, rng, k0 - 4 - int(rng.integers(3))), gate(M, 1, rng, k0 - 8 - int(rng.integers(3)))]
        for ops in ((-1,), (1,), (1, -1, -1, 1, 1)):
            K, T, _ = board(M, G, kb, ops, gap); u = np.concatenate(K)
            if len(np.unique(u, axis=0)) != len(u):
                bad = "重なり"; break
            e = run(np.concatenate([u, B]), T)
            if not final_ok(M, e, B, sum(ops)):
                bad = f"違う {len(ops)} {ops[0]}"; break
        n[bad or "できた"] += 1
        if not bad:
            return dict(M=M, G=G, kb=kb, gap=gap, seed=seed, cells=len(u)), n
    return None, n


if __name__ == "__main__":
    o = sys.argv[1]; sec = float(sys.argv[2]) if len(sys.argv) > 2 else 400; D = json.load(open(os.path.join(o, "module_words.json"))); N = int(os.environ.get("NP", 8)); n = collections.Counter(); S = []
    with Pool(N) as p:
        for g, c in p.imap_unordered(job, [(D[i % len(D)], 50 + i, sec) for i in range(N)]):
            n += c
            if g:
                S.append(g); print("できた：銃の級", g["M"].D["guns"], "時刻のずれ", g["M"].lane[1][0], "銃の間隔", (KA - g["kb"]) * 15, "最初のセル数", g["cells"], flush=True)
    print(dict(n)); pickle.dump(S, open(os.path.join(o, "module2.pkl"), "wb"))
