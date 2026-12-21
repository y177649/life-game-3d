"""3,6/5：周期 80 の銃の小さい種を探す。80 の時刻それぞれから、飛び去った宇宙船を除き、対称な組か 1 セルずつ除いて、まだ銃になるかを確かめる。
usage: python -X utf8 logic36_min80.py 入力.npy 出力.rle3 [秒]"""
import os
import sys
import time
from multiprocessing import Pool

import numpy as np

import gunsig
import logic36_r110_run as U
from logic36 import canon
from logic36_circuit import SH, V

P0 = 80; DS = [V(*d) for d in ((1, 0, 0), (-1, 0, 0), (0, 1, 0), (0, -1, 0), (0, 0, 1), (0, 0, -1))]


def near(c, r=25):
    return c[(abs(c) <= r).all(1)]


def srt(c):
    return c[np.lexsort(c.T)]


def gun(c, T=720):
    """T 世代後の中心が P0 世代ごとにくり返し、その間に外の数が増えるか"""
    if len(c) < 5:
        return False
    S = U.Sim(c, 16); S.run(200)
    if S.m == 0 or S.m > 20000:
        return False
    S.run(T - 200); a = S.cells(); S.run(P0); b = S.cells(); na, nb = near(a), near(b)
    if len(na) == 0 or len(b) <= len(a) or len(na) != len(nb) or not np.array_equal(srt(na), srt(nb)):
        return False
    S.run(P0); d = S.cells(); return len(d) - len(b) == len(b) - len(a)


def syms(c):
    """c を中心のまわりで変えない向きの全部（48 通りのうち）"""
    import itertools
    k = {tuple(x) for x in (2 * c - (c.min(0) + c.max(0))).tolist()}; R = []
    for p in itertools.permutations(range(3)):
        for s in itertools.product((1, -1), repeat=3):
            m = np.zeros((3, 3), np.int64); m[range(3), p] = s
            if {tuple(x) for x in ((2 * c - (c.min(0) + c.max(0))) @ m.T).tolist()} == k:
                R.append(m)
    return R


def shrink(a):
    t, c, seed, sec = a; rng = np.random.default_rng(seed); t0 = time.time()
    if not gun(c):
        return t, len(c), None
    best = c; R = syms(c); o2 = c.min(0) + c.max(0)
    while time.time() - t0 < sec:
        done = True; G = R if seed % 3 == 0 else [np.eye(3, dtype=np.int64)] if seed % 3 == 1 else R[: max(1, len(R) // 4)]; todo = {tuple(x) for x in best.tolist()}; orb = []
        while todo:
            x = np.array(min(todo, key=lambda v: rng.random())); q = {tuple(((m @ (2 * x - o2) + o2) // 2).tolist()) for m in G} & todo; orb.append(q); todo -= q | {tuple(x.tolist())}
        for q in orb:
            if time.time() - t0 > sec:
                break
            n = np.array([x for x in best.tolist() if tuple(x) not in q], np.int64)
            if len(n) and gun(n):
                best = n; done = False
        if done:
            seed += 1
            if seed % 3 == 0:
                break
    return t, len(c), best


if __name__ == "__main__":
    g = np.load(sys.argv[1]).astype(np.int64); sec = float(sys.argv[3]) if len(sys.argv) > 3 else 600; S = U.Sim(g, 18); S.run(800); L = []
    shp = {canon(SH[2 if False else k].at(i)) for k in list(SH)[:1] for i in range(20)}
    for t in range(80):
        c = S.cells(); n = near(c, 40); cl = gunsig.clusters({tuple(map(int, x)) for x in n}, 4); keep = [np.array(sorted(q), np.int64) for q in cl]; k2 = [q for q in keep if canon(q) not in shp and abs(q.mean(0)).max() < 16]
        if k2:
            x = np.concatenate(k2); L.append((len(x), t, x))
        S.run(1)
    L.sort(key=lambda x: x[0]); print("時刻ごとの中心のセル数（小さい順）", [(n, t) for n, t, _ in L[:10]], flush=True); B = None
    with Pool(int(os.environ.get("NP", 10))) as p:
        for t, n, b in p.imap_unordered(shrink, [(t, x, s, sec) for n, t, x in L[:40] for s in range(3)]):
            if b is not None and (B is None or len(b) < len(B)):
                B = b; print("時刻", t, ":", n, "→", len(b), (np.ptp(b, 0) + 1).tolist(), flush=True); np.save(sys.argv[2] + ".npy", b)
