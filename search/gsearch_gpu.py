"""3D Life グライダー探索（GPU版）

GPU: 対称な種の世代計算（ビット詰め）
CPU: 24世代後に形が変わっている「怪しい」実験だけ、物体に分けて動くか調べる

usage: python gsearch_gpu.py RULE SECONDS OUTFILE
"""
import json
import sys
import time

import numpy as np

import gpu3d
import gsearch2 as g

BATCH = 16384
CHECKS = (100, 150)   # この世代と、その24世代後を比べる
LAG = 24


def soups(rng, n):
    """対称な種をまとめて作る。GPU用のビット詰め (n,32,32) uint32 と対称の種類を返す"""
    dens = rng.uniform(0.2, 0.6, n).astype(np.float32)[:, None, None, None]
    R = (rng.random((n, 8, 10, 10), dtype=np.float32) < dens)
    sx = rng.integers(4, 9, n); sy = rng.integers(4, 11, n); sz = rng.integers(4, 11, n)
    R &= (np.arange(8)[None, :, None, None] < sx[:, None, None, None])
    R &= (np.arange(10)[None, None, :, None] < sy[:, None, None, None])
    R &= (np.arange(10)[None, None, None, :] < sz[:, None, None, None])
    sym = rng.integers(0, 7, n)
    out = np.zeros((n, 32, 32), np.uint32)   # GPU用のビット詰め形式で直接作る

    def place(idx, blk):
        if len(idx) == 0:
            return
        X, Y, Z = blk.shape[1:]
        ox, oy, oz = (32 - X) // 2, (32 - Y) // 2, (32 - Z) // 2
        by = np.packbits(blk, axis=-1, bitorder="little")            # (k,X,Y,ceil(Z/8))
        pad = np.zeros(by.shape[:-1] + (4,), np.uint8); pad[..., :by.shape[-1]] = by
        w = pad.view(np.uint32)[..., 0] << np.uint32(oz)
        out[idx, ox:ox + X, oy:oy + Y] = w

    for s in range(7):
        idx = np.nonzero(sym == s)[0]
        b = R[idx]
        if s == 0:                                   # 対称なし
            blk = b
        elif s in (1, 6):                            # x の鏡映
            blk = np.concatenate([b[:, ::-1], b], 1)
        elif s == 2:                                 # x,y の鏡映
            b = np.concatenate([b[:, ::-1], b], 1); blk = np.concatenate([b[:, :, ::-1], b], 2)
        elif s == 3:                                 # x,y,z の鏡映
            b = np.concatenate([b[:, ::-1], b], 1); b = np.concatenate([b[:, :, ::-1], b], 2)
            blk = np.concatenate([b[:, :, :, ::-1], b], 3)
        elif s == 4:                                 # z軸まわり180度回転
            blk = np.concatenate([b[:, ::-1, ::-1], b], 1)
        elif s == 5:                                 # y=z の対角鏡映
            blk = b
        if s in (5, 6):
            blk = blk | blk.transpose(0, 1, 3, 2)
        place(idx, blk)
    return out, sym


SNAPS = (100, 124, 150, 174)   # 100と124、150と174を比べる


def check(cells, syms, tbl, rule, found, seen):
    """怪しい実験の盤面を物体に分け、動くものを found に記録する"""
    labs = np.zeros(cells.shape, np.int32)
    pop = cells.reshape(len(cells), -1).sum(1)
    live = np.nonzero((pop > 0) & (pop < 4000))[0]
    g.label_batch(cells, labs, live)
    for i in live:
        q = np.argwhere(labs[i])
        ids = labs[i][q[:, 0], q[:, 1], q[:, 2]]
        order = np.argsort(ids, kind="stable"); q = q[order]; ids = ids[order]
        for pts in np.split(q, np.flatnonzero(np.diff(ids)) + 1):
            if not (4 <= len(pts) <= 150) or np.ptp(pts, 0).max() > 14:
                continue
            hk = (pts - pts.min(0)).tobytes()
            if hk in seen:
                continue
            r = g.test_glider(pts, tbl)
            if not r:
                if len(seen) > 3_000_000:
                    seen.clear()
                seen.add(hk); continue
            key = g.canon(pts - pts.min(0))
            f = found.setdefault(key, {"rule": rule, "period": r[0], "disp": r[1], "cells": int(len(pts)),
                                       "sym": int(syms[i]), "count": 0, "pts": (pts - pts.min(0)).tolist()})
            f["count"] += 1


def search(rule, seconds, seed=None, log=False):
    """種づくりも世代計算もGPU。2つの作業場所を交互に使い、CPUは怪しい実験の確認だけを行う"""
    bm, sm = gpu3d.masks(rule); tbl = g.parse(rule)
    global _GPU
    if "_GPU" not in globals():          # GPUと作業場所は1回だけ用意して使い回す（ルールごとに確保すると足りなくなる）
        G = gpu3d.GPU(); _GPU = (G, [gpu3d.Slot(G, BATCH, SNAPS) for _ in range(2)])
    G, slots = _GPU
    base = int(np.random.default_rng(seed).integers(0, 2**31)); batch_no = 0
    t0 = time.time(); n = 0; found = {}; seen = set(); ncand = 0
    for k in range(2):
        slots[k].enqueue(None, bm, sm, seed=base + batch_no); batch_no += 1
    k = 0
    while time.time() - t0 < seconds:
        h = slots[k].wait()
        syms = slots[k].hsym.copy()
        picks = []
        for a, b in ((0, 1), (2, 3)):
            cand = np.nonzero((h[a] != h[b]).reshape(BATCH, -1).any(1))[0]
            picks.append((h[b][cand].copy(), syms[cand]))
            ncand += len(cand)
        slots[k].enqueue(None, bm, sm, seed=base + batch_no); batch_no += 1   # すぐ次の仕事をGPUへ
        for ws, sy in picks:
            if len(ws):
                check(gpu3d.unpack(ws), sy, tbl, rule, found, seen)
        n += BATCH; k ^= 1
        if log:
            el = time.time() - t0
            print(f"  {n} exps, {n / el:.0f}/s, candidates {ncand / n:.1%}, glider phases {len(found)}", flush=True)
    slots[0].wait(); slots[1].wait()
    return n, found


if __name__ == "__main__":
    rule, secs, out = sys.argv[1], float(sys.argv[2]), sys.argv[3]
    n, found = search(rule, secs, log=True)
    with open(out, "a", encoding="utf-8") as f:
        for v in found.values():
            v["experiments"] = n
            f.write(json.dumps(v) + "\n")
    print(f"rule {rule}: {n} experiments in {secs:.0f}s ({n / secs:.0f}/s), {len(found)} glider phases")
    for v in sorted(found.values(), key=lambda v: (v["period"], v["cells"])):
        print(f"  period {v['period']:2d} disp {v['disp']} cells {v['cells']:3d} count {v['count']} sym {v['sym']}")
