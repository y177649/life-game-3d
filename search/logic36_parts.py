"""3,6/5 の論理回路の部品を探す（GPU）。宇宙船は銃が出す周期 20 のもの。

  pass : 2 隻が直角にぶつかり、1 隻だけが残る衝突（残った宇宙船の向きと、元の道からのずれを調べる）
  eater: 静物に宇宙船が当たり、宇宙船が消えて静物が元に戻る当たり方
  push : 静物に宇宙船が当たり、同じ静物がずれた位置に残る当たり方（押す・引く。記憶に使う）
  morph: push に、別の静物（または別の向き）に変わって残る当たり方も加えたもの

usage: python logic36_parts.py pass|eater|push|morph|reflect OUTDIR [--lib LIB.json] [--maxcells N]
"""
import argparse
import collections
import ctypes as C
import json
import os
import time

import numpy as np

import gungpu
from logic36 import D, P, X, Z, canon, key, rolls, seeds, stepk, unkey

DIRS = [X, (-1, 0, 0), (0, 1, 0), (0, -1, 0), Z, (0, 0, -1)]


def words(b):
    gungpu._chk(gungpu.cu.cuStreamSynchronize(b.stream), "sync")
    out = np.empty((b.batch, b.k.nx, b.k.ny), b.k.dtype)
    gungpu._chk(gungpu.cu.cuMemcpyDtoH_v2(out.ctypes.data, b.work[0].value, b.nbytes), "DtoH")
    return out


def span(v):
    """(n, L) の真偽 → いちばん外側どうしの幅"""
    L = v.shape[1]
    return np.where(v.any(1), L - np.argmax(v[:, ::-1], 1) - np.argmax(v, 1), 0)


def do_pass(a):
    gs, bs = rolls(X), rolls(Z); box = 64; g, b0 = gs[0], bs[0]
    fn = os.path.join(a.out, "seeds.npy")
    if not os.path.exists(fn):
        np.save(fn, np.array(list(seeds(gs, bs, box)), np.int64).reshape(-1, 10))
    S = np.load(fn); t0 = time.time()
    table = {}
    for d in DIRS:
        for ph, f in enumerate(rolls(d)[0].frames):
            m = np.zeros((20, 20, 64), np.uint8); m[tuple((f - f.min(0)).T)] = 1
            table[np.packbits(m, axis=-1, bitorder="little").tobytes()] = (d, ph, f.min(0))
    lists, base = [], []
    for s in (g, b0):
        for f in s.frames:
            base.append(f.min(0)); lists.append(f - f.min(0))
    base = np.array(base)
    ph, t = S[:, 2], S[:, 6]; p, o = S[:, 3:6], S[:, 7:10]
    la, lb = t % P, P + (t + ph) % P
    pa = base[la] + (t // P * D)[:, None] * np.array(X) + o
    pb = base[lb] + ((t + ph) // P * D)[:, None] * np.array(Z) + o + p
    desc = np.concatenate([la[:, None], pa, lb[:, None], pb], 1).astype(np.int32)
    K = gungpu.Kernels("3,6/5", box, box, 64); b = gungpu.Batch(K, 8192, 128, 8, 48, 2, 400); b.set_lists(lists)
    res = []
    for i in range(0, len(S), b.batch):
        n = min(b.batch, len(S) - i); ds = np.full((b.batch, 8), -1, np.int32); ds[:n] = desc[i:i + n]
        b.place(np.arange(b.batch), ds); todo = np.ones(n, bool)
        for c in range(1, 11):
            b.run_chunk(); b.wait()
            if c < 3:
                continue
            w = words(b)[:n]
            sx, sy = span((w != 0).any(2)), span((w != 0).any(1))
            zo = np.bitwise_or.reduce(w.reshape(n, -1), 1)
            sz = span(np.unpackbits(zo.view(np.uint8).reshape(n, 8), axis=1, bitorder="little").astype(bool))
            js = np.nonzero(todo & (sx > 0) & (sx < 20) & (sy < 20) & (sz < 20))[0]
            if len(js) == 0:
                continue
            nw, cw = norm(w[js]); nw = np.ascontiguousarray(nw[:, :20, :20])
            for m, j in enumerate(js):
                r = table.get(nw[m].tobytes())
                if r is None:
                    continue
                todo[j] = False; d, fp, fm = r; T = int(t[i + j]) + 8 * c
                pos = cw[m] - fm - o[i + j]                       # 時刻 T に位相 fp で pos にいる
                # 元の道（G: 位相 T、位置 0／B: 位相 T+ph、位置 p）からのずれ
                kind, dt, dp = "turn", None, None
                for nm, dd, tt, q in (("G", X, T, np.zeros(3, int)), ("B", Z, T + int(ph[i + j]), p[i + j])):
                    if d == dd:
                        k = (tt - fp) // P                              # tt = fp + 20k + dt
                        dt = int(tt - fp - P * k); dp = (pos - q - k * D * np.array(dd)).tolist(); kind = nm
                res.append([kind, int(ph[i + j]), *map(int, p[i + j]), int(t[i + j]), dt, dp, list(map(int, d)), int(fp), pos.tolist(), T])
    json.dump(res, open(os.path.join(a.out, "pass.json"), "w"))
    c = collections.Counter((r[0], r[6] == 0 and r[7] == [0, 0, 0]) for r in res)
    print(f"{len(S):,} 組 {time.time() - t0:.0f} 秒。1 隻だけ残る {len(res)}。（残る方, ずれなし）: {dict(c)}")
    sh = collections.Counter((r[0], r[6], tuple(r[7] or ())) for r in res)
    print("多いずれ", sh.most_common(8))


def norm(w):
    """(n, NX, NY) のワードの形を、最小の角が原点にくるようにそろえる。(そろえた形, 最小の角)"""
    n, nx, ny = w.shape
    x0, y0 = np.argmax((w != 0).any(2), 1), np.argmax((w != 0).any(1), 1)
    zo = np.bitwise_or.reduce(w.reshape(n, -1), 1)
    z0 = np.argmax(np.unpackbits(zo.view(np.uint8).reshape(n, 8), axis=1, bitorder="little"), 1)
    i = np.arange(n)[:, None, None]
    r = w[i, (np.arange(nx)[None] + x0[:, None])[:, :, None] % nx, (np.arange(ny)[None] + y0[:, None])[:, None, :] % ny]
    return r >> z0[:, None, None].astype(np.uint64), np.stack([x0, y0, z0], 1)


def do_eater(a):
    from collide_gpu import Library
    lib = Library(a.lib, "3,6/5", 1, a.maxcells); sh = rolls(Z)[0]; t0 = time.time(); nx = ny = 32
    ob = [i for i, o in enumerate(lib.objs) if o["period"] == 1]
    K = gungpu.Kernels("3,6/5", nx, ny, 64); b = gungpu.Batch(K, 16384, 128, 8, 48, 2, 400); b.track = True
    lists = [f - f.min(0) for f in sh.frames]; vs, seen = [], set()
    for i in ob:
        for v in range(len(lib.cells[i])):
            c = np.asarray(lib.cells[i][v][0], np.int64); c = c - c.min(0)
            if canon(c) in seen or (c.max(0) > 13).any():
                continue
            seen.add(canon(c)); vs.append((i, c)); lists.append(c)
    b.set_lists(lists)
    f0 = [f.min(0) for f in sh.frames]; lo = np.min(f0, 0); hi = np.max([f.max(0) for f in sh.frames], 0)
    ds, inf = [], []
    for k, (i, c) in enumerate(vs):
        s = c.max(0) + 1; at = np.array([(nx - s[0]) // 2, (ny - s[1]) // 2, 40])
        for dx in range(-hi[0] - 1, s[0] - lo[0] + 1):
            for dy in range(-hi[1] - 1, s[1] - lo[1] + 1):
                for dz in range(D):
                    q = at + [dx, dy, -(sh.frames[0][:, 2].max() + 4 + dz)]      # 位相 0 の置き場所
                    ds.append([0, *(q + f0[0]), P + k, *at]); inf.append((k, dx, dy, int(q[2] - at[2])))
    ds = np.array(ds, np.int32); hits = []
    print(f"静物 {len(ob)} 種類、向き {len(vs)}、当て方 {len(ds):,}", flush=True)
    ref = np.zeros((len(vs), nx, ny), np.uint64)
    for k, (i, c) in enumerate(vs):
        s = c.max(0) + 1; at = np.array([(nx - s[0]) // 2, (ny - s[1]) // 2, 40]); m = np.zeros((nx, ny, 64), np.int8)
        m[tuple((c + at).T)] = 1; ref[k] = K.pack(m)
    nref, cref = norm(ref); moves = []; rdict = {nref[k].tobytes(): k for k in range(len(vs))}
    for i in range(0, len(ds), b.batch):
        n = min(b.batch, len(ds) - i); q = np.full((b.batch, 8), -1, np.int32); q[:n] = ds[i:i + n]
        b.place(np.arange(b.batch), q)
        for _ in range(12):
            b.run_chunk()
        b.wait(); kt, _, _ = b.tracked(); w = words(b)[:n]
        if a.what == "morph":
            k = q[:n, 4] - P; js = np.nonzero((kt[:n] == 0) & (w != 0).any((1, 2)))[0]
            nw, cw = norm(w[js])
            for m, j in enumerate(js):
                r = rdict.get(nw[m].tobytes())
                if r is not None:
                    moves.append((*map(int, inf[i + j]), r, *(int(x) for x in cw[m] - cref[k[j]])))
            continue
        if a.what == "push":
            k = q[:n, 4] - P; nw, cw = norm(w)
            good = (nw == nref[k]).all((1, 2)) & (kt[:n] == 0) & (cw != cref[k]).any(1)
            moves += [(*inf[i + j], *(cw[j] - cref[k[j]]).tolist()) for j in np.nonzero(good)[0]]
            continue
        good = (w == ref[q[:n, 4] - P]).all((1, 2)) & (kt[:n] == 0)
        hits += [inf[i + j] for j in np.nonzero(good)[0]]
    if a.what == "morph":
        json.dump({"shapes": [c.tolist() for _, c in vs], "hits": moves}, open(os.path.join(a.out, "morph.json"), "w"))
        print(f"{time.time() - t0:.0f} 秒。当てたあと静物 1 つになる {len(moves)}、うち形が変わる {sum(m[0] != m[4] for m in moves)}、動く {sum(m[0] == m[4] and any(m[5:]) for m in moves)}")
        return
    if a.what == "push":
        out = []
        for k, dx, dy, dz, *mv in moves:          # 端のない空間で確かめる
            c = vs[k][1]; e = np.sort(key(c + mv)); s = np.sort(key(np.concatenate([c, sh.frames[0] + [dx, dy, dz]])))
            for t in range(1, 97):
                s = stepk(s)
                if np.array_equal(s, e):
                    out.append({"obj": vs[k][0], "cells": c.tolist(), "ship": [dx, dy, dz], "move": mv, "gens": t}); break
        out.sort(key=lambda r: (len(r["cells"]), r["gens"])); json.dump(out, open(os.path.join(a.out, "push.json"), "w"))
        c = collections.Counter((r["obj"], len(r["cells"]), tuple(r["move"])) for r in out)
        ax = {k: v for k, v in c.items() if k[2][:2] == (0, 0)}
        print(f"{time.time() - t0:.0f} 秒。ずれた位置に残る当たり方 {len(out)}（GPU {len(moves)}）。（静物, セル, ずれ）の種類 {len(c)}")
        print("多いもの", c.most_common(8)); print("進む向きだけのずれ", sorted(ax.items(), key=lambda x: x[0][1])[:12])
        return
    out = []
    for k, dx, dy, dz in hits:
        c = vs[k][1]; e = np.sort(key(c)); s = np.sort(key(np.concatenate([c, sh.frames[0] + [dx, dy, dz]]))); back = None
        for t in range(1, 97):
            s = stepk(s)
            if np.array_equal(s, e):
                back = t; break
        if back:
            out.append({"obj": vs[k][0], "cells": c.tolist(), "ship": [dx, dy, dz], "gens": back})
    out.sort(key=lambda r: (len(r["cells"]), r["gens"]))
    json.dump(out, open(os.path.join(a.out, "eaters.json"), "w"))
    print(f"{time.time() - t0:.0f} 秒。イーター {len(out)}（GPU {len(hits)}）。小さい順 (セル, 世代): {[(len(r['cells']), r['gens']) for r in out[:6]]}、静物 {len({r['obj'] for r in out})} 種類")


def do_reflect(a):
    """静物に当たって、静物が残り（または別の静物に変わり）、宇宙船が別の向きに 1 隻出る当たり方"""
    J = json.load(open(os.path.join(a.out, "morph.json"))); vs = [np.array(c, np.int64) for c in J["shapes"]]
    sh = rolls(Z)[0]; t0 = time.time(); box = 64; table = {}
    for d in DIRS:
        for ph, f in enumerate(rolls(d)[0].frames):
            m = np.zeros((20, 20, 64), np.uint8); m[tuple((f - f.min(0)).T)] = 1
            table[np.packbits(m, axis=-1, bitorder="little").tobytes()] = (d, ph, f.min(0))
    K = gungpu.Kernels("3,6/5", box, box, 64); b = gungpu.Batch(K, 8192, 128, 8, 48, 2, 400)
    f0 = sh.frames[0].min(0); lo = np.min([f.min(0) for f in sh.frames], 0); hi = np.max([f.max(0) for f in sh.frames], 0)
    seen, use = set(), []                                  # 進む軸のまわりに回したもの・鏡は 1 つにする（結果も同じように回る）
    from logic36 import orients
    for k, c in enumerate(vs):
        kk = min(canon(c @ m.T) for m in orients() if m[2, 2] == 1)
        if kk not in seen:
            seen.add(kk); use.append(k)
    b.set_lists([f - f.min(0) for f in sh.frames] + [vs[k] for k in use]); ds, inf = [], []; ref = np.zeros((len(use), box, box), np.uint64)
    for u, k in enumerate(use):
        c = vs[k]; s = c.max(0) + 1; at = (box - s) // 2; m = np.zeros((box, box, 64), np.int8); m[tuple((c + at).T)] = 1; ref[u] = K.pack(m)
        for dx in range(-hi[0] - 1, s[0] - lo[0] + 1):
            for dy in range(-hi[1] - 1, s[1] - lo[1] + 1):
                for dz in range(D):
                    q = at + [dx, dy, -(sh.frames[0][:, 2].max() + 4 + dz)]
                    ds.append([0, *(q + f0), P + u, *at]); inf.append((k, dx, dy, int(q[2] - at[2])))
    ds = np.array(ds, np.int32); res = {}; print(f"静物の向き {len(use)}、当て方 {len(ds):,}", flush=True)
    for i in range(0, len(ds), b.batch):
        n = min(b.batch, len(ds) - i); q = np.full((b.batch, 8), -1, np.int32); q[:n] = ds[i:i + n]; b.place(np.arange(b.batch), q)
        for c in range(1, 11):
            b.run_chunk()
            if c < 4:
                continue
            w = words(b)[:n]; r = ref[q[:n, 4] - P]; keep = ((w & r) == r).all((1, 2)); w = w ^ r
            sx, sy = span((w != 0).any(2)), span((w != 0).any(1)); js = np.nonzero(keep & (sx > 0) & (sx < 20) & (sy < 20))[0]
            if len(js) == 0:
                continue
            nw, cw = norm(w[js]); nw = np.ascontiguousarray(nw[:, :20, :20])
            for m, j in enumerate(js):
                h = table.get(nw[m].tobytes())
                if h and h[0] != Z and i + j not in res:
                    at = q[j, 5:8]; res[i + j] = [*map(int, inf[i + j]), list(h[0]), int(h[1]), (cw[m] - h[2] - at).tolist(), 8 * c]
    out = []
    for k, dx, dy, dz, d, ph, pos, T in res.values():
        s = np.sort(key(np.concatenate([vs[k], sh.frames[0] + [dx, dy, dz]])))
        for _ in range(T):
            s = stepk(s)
        if np.array_equal(s, np.sort(key(np.concatenate([vs[k], rolls(tuple(d))[0].frames[ph] + pos])))):
            out.append([k, dx, dy, dz, d, ph, pos, T])
    json.dump(out, open(os.path.join(a.out, "reflect.json"), "w"))
    print(f"{time.time() - t0:.0f} 秒。曲がって静物が戻る: GPU {len(res)}、端のない空間でも本物 {len(out)}", collections.Counter((tuple(r[4]), len(vs[r[0]])) for r in out).most_common(8))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("what"); ap.add_argument("out")
    ap.add_argument("--lib", default="results/campaign/lib/v45.json"); ap.add_argument("--maxcells", type=int, default=60)
    a = ap.parse_args(); os.makedirs(a.out, exist_ok=True)
    {"pass": do_pass, "eater": do_eater, "push": do_eater, "morph": do_eater, "reflect": do_reflect}[a.what](a)
