"""3D Life glider search (Numba版): 生きている範囲だけを計算 + 全コア並列

usage: python gsearch2.py RULE SECONDS OUTFILE
"""
import itertools
import json
import sys
import time

import numba as nb
import numpy as np

M = 32
BATCH = 512
CHECKS = (30, 60, 100, 150)
MAXP = 16


def parse(rule):
    e, f = rule.split("/")
    tbl = np.zeros(64, np.int8)  # index = 2*neighbors + alive
    for v in f.split(","):
        if v: tbl[2 * int(v)] = 1
    for v in e.split(","):
        if v: tbl[2 * int(v) + 1] = 1
    return tbl


@nb.njit
def gen1(c, o, tbl, bb):
    """1世代。bb = [x0,x1,y0,y1,z0,z1]（生きている範囲、含む）。範囲を更新して返す。"""
    if bb[0] > bb[1]:
        return
    lo = np.empty(3, np.int64); hi = np.empty(3, np.int64)
    for a in range(3):
        l = bb[2 * a] - 1; h = bb[2 * a + 1] + 1
        if l < 0 or h >= M:
            l = 0; h = M - 1
        lo[a] = l; hi[a] = h
    # 出力側を範囲内だけクリア（範囲外はもともと0）
    nx0, nx1, ny0, ny1, nz0, nz1 = M, -1, M, -1, M, -1
    for x in range(lo[0], hi[0] + 1):
        for y in range(lo[1], hi[1] + 1):
            for z in range(lo[2], hi[2] + 1):
                s = 0
                for dx in (-1, 0, 1):
                    xx = (x + dx) % M
                    for dy in (-1, 0, 1):
                        yy = (y + dy) % M
                        for dz in (-1, 0, 1):
                            s += c[xx, yy, (z + dz) % M]
                me = c[x, y, z]
                v = tbl[2 * (s - me) + me]
                o[x, y, z] = v
                if v:
                    if x < nx0: nx0 = x
                    if x > nx1: nx1 = x
                    if y < ny0: ny0 = y
                    if y > ny1: ny1 = y
                    if z < nz0: nz0 = z
                    if z > nz1: nz1 = z
    # 前の範囲のうち今回計算しなかった部分は無い（範囲は広がるだけ見る）ので、c をクリアして入れ替え
    for x in range(lo[0], hi[0] + 1):
        for y in range(lo[1], hi[1] + 1):
            for z in range(lo[2], hi[2] + 1):
                c[x, y, z] = o[x, y, z]
                o[x, y, z] = 0
    bb[0], bb[1], bb[2], bb[3], bb[4], bb[5] = nx0, nx1, ny0, ny1, nz0, nz1


@nb.njit(parallel=True)
def advance(cs, os_, tbl, bbs, n):
    for i in nb.prange(cs.shape[0]):
        for _ in range(n):
            gen1(cs[i], os_[i], tbl, bbs[i])


@nb.njit
def label1(c, lab):
    """距離2以内（5×5×5）でつながるセルを1つの物体としてラベル付け。物体数を返す。"""
    lab[:] = 0
    k = 0
    stack = np.empty((M * M * M, 3), np.int64)
    for x in range(M):
        for y in range(M):
            for z in range(M):
                if c[x, y, z] and lab[x, y, z] == 0:
                    k += 1
                    lab[x, y, z] = k; sp = 0
                    stack[0, 0] = x; stack[0, 1] = y; stack[0, 2] = z; sp = 1
                    while sp:
                        sp -= 1
                        px = stack[sp, 0]; py = stack[sp, 1]; pz = stack[sp, 2]
                        for dx in range(-2, 3):
                            for dy in range(-2, 3):
                                for dz in range(-2, 3):
                                    qx = (px + dx) % M; qy = (py + dy) % M; qz = (pz + dz) % M
                                    if c[qx, qy, qz] and lab[qx, qy, qz] == 0:
                                        lab[qx, qy, qz] = k
                                        stack[sp, 0] = qx; stack[sp, 1] = qy; stack[sp, 2] = qz; sp += 1
    return k


@nb.njit(parallel=True)
def label_batch(cs, labs, live):
    for t in nb.prange(live.shape[0]):
        i = live[t]
        label1(cs[i], labs[i])


def bbox(u):
    q = np.argwhere(u)
    if len(q) == 0:
        return np.array([M, -1, M, -1, M, -1])
    mn, mx = q.min(0), q.max(0)
    return np.array([mn[0], mx[0], mn[1], mx[1], mn[2], mx[2]])


SYMS = ["none", "mx", "mxy", "mxyz", "rot2z", "diag", "mx_diagyz"]


def soup(rng, sym):
    sx, sy, sz = rng.integers(4, 9), rng.integers(4, 11), rng.integers(4, 11)
    b = (rng.random((sx, sy, sz)) < rng.uniform(0.2, 0.6)).astype(np.int8)
    if sym in ("mx", "mxy", "mxyz", "mx_diagyz"):
        b = np.concatenate([b, b[::-1]], 0) if rng.random() < .5 else np.concatenate([b, b[-2::-1]], 0)
    if sym in ("mxy", "mxyz"):
        b = np.concatenate([b, b[:, ::-1]], 1)
    if sym == "mxyz":
        b = np.concatenate([b, b[:, :, ::-1]], 2)
    if sym == "rot2z":
        b = np.concatenate([b, b[::-1, ::-1]], 0)
    if sym in ("diag", "mx_diagyz"):
        n = max(b.shape[1], b.shape[2]); t = np.zeros((b.shape[0], n, n), np.int8)
        t[:, :b.shape[1], :b.shape[2]] = b
        b = t | t.transpose(0, 2, 1)
    b = b[:M - 8, :M - 8, :M - 8]
    u = np.zeros((M, M, M), np.int8)
    o = [(M - d) // 2 for d in b.shape]
    u[o[0]:o[0] + b.shape[0], o[1]:o[1] + b.shape[1], o[2]:o[2] + b.shape[2]] = b
    return u


def canon(pts):
    best = None
    for perm in itertools.permutations(range(3)):
        for sg in itertools.product((1, -1), repeat=3):
            b = pts[:, perm] * np.array(sg); b = b - b.min(0)
            k = tuple(map(tuple, b[np.lexsort(b.T[::-1])]))
            if best is None or k < best:
                best = k
    return best


def test_glider(pts, tbl):
    """物体が平行移動するなら (周期, 移動量) を返す。"""
    pts = pts - pts.min(0)
    if pts.max() > 14:
        return None
    c = np.zeros((M, M, M), np.int8); c[tuple((pts + 8).T)] = 1
    o = np.zeros_like(c); bb = bbox(c)
    ref = pts[np.lexsort(pts.T[::-1])]
    for p in range(1, MAXP + 1):
        gen1(c, o, tbl, bb)
        q = np.argwhere(c)
        if len(q) == 0 or len(q) > 4 * len(pts) + 40:
            return None
        if len(q) == len(pts):
            mn = q.min(0); qq = q - mn
            if np.array_equal(qq[np.lexsort(qq.T[::-1])], ref):
                d = mn - 8
                return (p, d.tolist()) if d.any() else None
    return None


def search(rule, seconds, seed=None):
    tbl = parse(rule)
    rng = np.random.default_rng(seed)
    t0 = time.time(); n = 0; found = {}
    os_ = np.zeros((BATCH, M, M, M), np.int8)
    labs = np.zeros((BATCH, M, M, M), np.int32)
    seen = set()  # 物体の形（向きごと）のうち、グライダーでないと分かったもの
    while time.time() - t0 < seconds:
        syms = [SYMS[i] for i in rng.integers(0, len(SYMS), BATCH)]
        cs = np.stack([soup(rng, s) for s in syms])
        bbs = np.stack([bbox(u) for u in cs])
        g = 0
        for chk in CHECKS:
            advance(cs, os_, tbl, bbs, chk - g); g = chk
            pop = cs.reshape(BATCH, -1).sum(1)
            live = np.nonzero((pop > 0) & (pop < 4000))[0]
            label_batch(cs, labs, live)
            for i in live:
                q = np.argwhere(labs[i])
                ids = labs[i][q[:, 0], q[:, 1], q[:, 2]]
                order = np.argsort(ids, kind="stable"); q = q[order]; ids = ids[order]
                cuts = np.flatnonzero(np.diff(ids)) + 1
                for pts in np.split(q, cuts):
                    if 4 <= len(pts) <= 150:
                        if np.ptp(pts, 0).max() > 14:
                            continue
                        rel = pts - pts.min(0)
                        hk = rel.tobytes()
                        if hk in seen:
                            continue
                        r = test_glider(pts, tbl)
                        if not r:
                            if len(seen) > 3_000_000:
                                seen.clear()
                            seen.add(hk)
                            continue
                        if r:
                            key = canon(pts - pts.min(0))
                            f = found.setdefault(key, {"rule": rule, "period": r[0], "disp": r[1],
                                                       "cells": int(len(pts)), "sym": syms[i], "count": 0,
                                                       "pts": (pts - pts.min(0)).tolist()})
                            f["count"] += 1
        n += BATCH
    return n, found


if __name__ == "__main__":
    rule, secs, out = sys.argv[1], float(sys.argv[2]), sys.argv[3]
    t = time.time(); search(rule, 0.1, 0)  # JIT compile
    print(f"compile {time.time() - t:.1f}s", flush=True)
    n, found = search(rule, secs)
    with open(out, "a", encoding="utf-8") as f:
        for v in found.values():
            f.write(json.dumps(v) + "\n")
    print(f"rule {rule}: {n} experiments in {secs:.0f}s ({n / secs:.0f}/s), {len(found)} glider phases")
    for v in sorted(found.values(), key=lambda v: (v["period"], v["cells"])):
        print(f"  period {v['period']:2d} disp {v['disp']} cells {v['cells']:3d} count {v['count']} sym {v['sym']}")
