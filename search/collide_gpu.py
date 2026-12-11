"""振動子どうしをぶつけて、銃になる組み合わせを GPU で総当たりする。

2次元のゴスパーのグライダー銃は、2つの往復する振動子（queen bee shuttle）が決まった位置と位相で
ぶつかってできている。3次元でも、探索で出てきた振動子（objlib.py の一覧）を2つずつ、
  - B の向き（48 通り。同じ形になる向きは1つにまとめる）
  - B の位相（A は位相 0 に固定）
  - B の位置（すべての位相を合わせた「足跡」どうしが重ならず、距離 dist 以下になる位置すべて）
の総当たりで並べ、GPU で動かして決着を調べる（gungpu.py の仕組みをそのまま使う）。
「周期的で、壁にセルが届き続ける」もの（cand）は、gunsearch_gpu.py と同じ2段の確認を CPU で行う。
組み合わせて新しい周期の振動子になったもの（部品の周期の最小公倍数の約数でない周期）も例を残す。

usage:
  python collide_gpu.py LIB.json OUTDIR --rule 4,5/5 [--minp 3] [--dist 2] [--batch 32768] [--chunk 2]
                        [--win 4] [--tmax 4096] [--workers 2] [--count]

OUTDIR/progress.log, candidates.jsonl, guns.jsonl（と .rle3）, oscillators.jsonl, summary.json
"""
import argparse
import hashlib
import json
import math
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from objlib import SYMS, orient          # noqa: E402
import satparts as P                     # noqa: E402

KEYM = 1 << 10


def enc(a):
    """整数の座標 (n, 3) → 1つの整数（集合の計算用）"""
    a = np.asarray(a, np.int64) + 512
    return (a[:, 0] * KEYM + a[:, 1]) * KEYM + a[:, 2]


def dec(k):
    k = np.asarray(k, np.int64)
    return np.stack([k // (KEYM * KEYM), (k // KEYM) % KEYM, k % KEYM], 1) - 512


def phases_of(cells, S, B, q):
    ph = [frozenset(map(tuple, cells))]
    for _ in range(q - 1):
        ph.append(frozenset(P.life(ph[-1], S, B)))
    assert frozenset(P.life(ph[-1], S, B)) == ph[0], "周期が合わない"
    return ph


def variants(ph):
    """48 通りの向き（同じ形になる向きは1つ）。返り値: [位相ごとのセルの配列]（足跡の最小を 0 にそろえる）"""
    out, seen = [], set()
    for s in SYMS:
        o = [orient(f, s) for f in ph]
        m = [min(c[a] for f in o for c in f) for a in range(3)]
        o = [np.array(sorted((c[0] - m[0], c[1] - m[1], c[2] - m[2]) for c in f), np.int64) for f in o]
        k = o[0].tobytes()
        if k in seen:
            continue
        seen.add(k); out.append(o)
    return out


def near_offsets(Af, Bf, dist):
    """B の足跡 Bf を d だけずらしたとき、A の足跡 Af と重ならず、距離 dist 以下になる d の一覧"""
    r = np.arange(-dist, dist + 1)
    cube = np.stack(np.meshgrid(r, r, r, indexing="ij"), -1).reshape(-1, 3)
    dil = np.unique((Af[:, None, :] + cube[None]).reshape(-1, 3), axis=0)
    cand = np.unique(enc((dil[:, None, :] - Bf[None]).reshape(-1, 3)))
    over = np.unique(enc((Af[:, None, :] - Bf[None]).reshape(-1, 3)))
    return dec(cand[~np.isin(cand, over)])


class Library:
    def __init__(self, path, rule, minp=3, maxcells=200):
        self.rule = rule
        self.S, self.B = P.parse(rule)
        objs = json.load(open(path, encoding="utf-8")).get(rule, [])
        self.objs = [o for o in objs if o["period"] >= minp and o["pop_max"] <= maxcells]
        self.lists = []            # GPU に置くセルの一覧
        self.var = []              # var[i][v][φ] = 一覧の番号
        self.cells = []            # cells[i][v][φ] = セルの配列
        self.foot = []             # foot[i][v] = 足跡
        for o in self.objs:
            ph = phases_of(o["cells"], self.S, self.B, o["period"])
            vs = variants(ph)
            ids, cs, fs = [], [], []
            for vph in vs:
                ids.append([len(self.lists) + k for k in range(len(vph))])
                self.lists.extend([v.tolist() for v in vph])
                cs.append(vph)
                fs.append(np.unique(np.concatenate(vph), axis=0))
            self.var.append(ids); self.cells.append(cs); self.foot.append(fs)

    def pairs(self, kind="all", minp_pair=0):
        """組み合わせ。kind="self": 同じ部品どうしだけ（ゴスパー銃は同じ振動子2つ）、"all": すべて。
        minp_pair: 2つのうち少なくとも一方の周期がこれ以上のものだけ"""
        n = len(self.objs)
        P_ = [o["period"] for o in self.objs]
        out = [(i, j) for i in range(n) for j in range(i, n) if (kind == "all" or i == j) and max(P_[i], P_[j]) >= minp_pair]
        return out

    def seeds(self, i, j, dist, box, margin=3):
        """A = i（向き 0、位相 0）と B = j（すべての向き・位相）を近くに置いた種。
        返り値: desc (n, 8) と、記録用の info (n, 7) = (i, j, 向き, 位相, dx, dy, dz)"""
        A0 = self.cells[i][0][0]; Af = self.foot[i][0]
        a0min, a0max = A0.min(0), A0.max(0)
        box = np.array(box)
        for v, vph in enumerate(self.cells[j]):
            D = near_offsets(Af, self.foot[j][v], dist)
            if len(D) == 0:
                continue
            for ph, Bc in enumerate(vph):
                umin = np.minimum(a0min, Bc.min(0) + D); umax = np.maximum(a0max, Bc.max(0) + D)
                ext = umax - umin + 1
                ok = np.all(ext <= box - 2 * margin, 1)
                if not ok.any():
                    continue
                d = D[ok]; base = (box - ext[ok]) // 2 - umin[ok]
                n = len(d)
                desc = np.empty((n, 8), np.int32)
                desc[:, 0] = self.var[i][0][0]; desc[:, 1:4] = base
                desc[:, 4] = self.var[j][v][ph]; desc[:, 5:8] = base + d
                info = np.empty((n, 7), np.int32)
                info[:, 0] = i; info[:, 1] = j; info[:, 2] = v; info[:, 3] = ph; info[:, 4:7] = d
                yield desc, info

    def count(self, dist, box, kind="all", minp_pair=0):
        tot = 0; per = {}
        for i, j in self.pairs(kind, minp_pair):
            n = sum(len(d) for d, _ in self.seeds(i, j, dist, box))
            per[(i, j)] = n; tot += n
        return tot, per


def host_cells(lib, desc):
    """desc 1行ぶんの種のセル（GPU と同じ組み立て方。確認用）"""
    out = set()
    for part in range(2):
        idx = desc[4 * part]
        if idx < 0:
            continue
        o = desc[4 * part + 1: 4 * part + 4]
        for c in lib.lists[idx]:
            out.add((c[0] + o[0], c[1] + o[1], c[2] + o[2]))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("lib")
    ap.add_argument("out")
    ap.add_argument("--rule", required=True)
    ap.add_argument("--minp", type=int, default=3, help="この周期以上の振動子を使う")
    ap.add_argument("--maxcells", type=int, default=200)
    ap.add_argument("--dist", type=int, default=2, help="足跡どうしの距離の上限")
    ap.add_argument("--pairs", default="all", choices=["all", "self"], help="self: 同じ部品どうしだけ")
    ap.add_argument("--minp-pair", type=int, default=0, help="2つのうち少なくとも一方の周期がこれ以上の組だけ")
    ap.add_argument("--box", default="32,32,32")
    ap.add_argument("--batch", type=int, default=32768)
    ap.add_argument("--chunk", type=int, default=2)
    ap.add_argument("--H", type=int, default=512)
    ap.add_argument("--pmax", type=int, default=480)
    ap.add_argument("--win", type=int, default=4)
    ap.add_argument("--tmax", type=int, default=4096)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--pad", type=int, default=24)
    ap.add_argument("--keep-osc", type=int, default=5)
    ap.add_argument("--count", action="store_true", help="種の数を数えるだけ")
    ap.add_argument("--limit", type=int, default=0, help="試しに走らせるときの種の数の上限")
    a = ap.parse_args()
    assert a.pmax + a.win < a.H
    nx, ny, zb = map(int, a.box.split(","))
    lib = Library(a.lib, a.rule, a.minp, a.maxcells)
    print(f"{a.rule}: 振動子 {len(lib.objs)} 種類（周期 {[o['period'] for o in lib.objs]}）、向きと位相の組 {len(lib.lists)}", flush=True)
    if a.count:
        tot, per = lib.count(a.dist, (nx, ny, zb), a.pairs, a.minp_pair)
        print(f"種の数 {tot:,}（組み合わせ {len(per)}）")
        for (i, j), n in sorted(per.items(), key=lambda kv: -kv[1])[:10]:
            print(f"  {i}×{j}（周期 {lib.objs[i]['period']}×{lib.objs[j]['period']}）: {n:,}")
        return

    import gungpu
    import ship_info
    from gunsearch_gpu import shape_job, verify_job

    os.makedirs(a.out, exist_ok=True)
    K = gungpu.Kernels(a.rule, nx, ny, zb)
    batches = [gungpu.Batch(K, a.batch, a.H, a.chunk, a.pmax, a.win, a.tmax) for _ in range(2)]
    for b in batches:
        b.set_lists(lib.lists)
        b.info = np.full((a.batch, 7), -1, np.int32)
        b.active = np.zeros(a.batch, bool)
    vshape = (nx + 2 * a.pad, ny + 2 * a.pad, zb + 2 * a.pad)
    pool = ProcessPoolExecutor(max_workers=a.workers)
    pending1, pending, seen, seen_shape = [], [], set(), set()
    stat = {"cand": 0, "shape_done": 0, "unique": 0, "verified": 0, "rejected": 0, "guns": 0, "dropped": 0}
    log = open(os.path.join(a.out, "progress.log"), "a", encoding="utf-8")
    osc_kept = {}

    def say(msg):
        line = time.strftime("%m-%d %H:%M:%S ") + msg
        print(line, flush=True); log.write(line + "\n"); log.flush()

    def write(name, rec):
        with open(os.path.join(a.out, name), "a", encoding="utf-8") as f:
            f.write(json.dumps(rec) + "\n")

    def collect():
        for item in [x for x in pending1 if x[1].done()]:
            pending1.remove(item)
            rec, fut = item
            r = fut.result(); stat["shape_done"] += 1
            if r is not None:
                rec["shape"] = r
                k = r["key"]
                if k in seen_shape:
                    continue
                seen_shape.add(k)
            stat["unique"] += 1
            if len(pending) >= 256:
                stat["dropped"] += 1; continue
            pending.append((rec, pool.submit(verify_job, (a.rule, rec["cells"], vshape, a.tmax + 8 * a.pad + 2048, 1024))))
        for item in [x for x in pending if x[1].done()]:
            pending.remove(item)
            rec, fut = item
            r = fut.result(); stat["verified"] += 1
            if not r:
                stat["rejected"] += 1; continue
            rec.update(r); stat["guns"] += 1
            if r.get("long"):
                say(f"★ 大きな箱でも落ち着かない種 {rec['pair']} cells {len(rec['cells'])}")
            else:
                say(f"★ 銃の候補 period {r['period']} kill/period {r['kill_per_period']} {rec['pair']} cells {len(rec['cells'])}")
                name = f"gun_{a.rule.replace('/', '_').replace(',', '')}_p{r['period']}_{stat['guns']}.rle3"
                open(os.path.join(a.out, name), "w", encoding="utf-8").write(ship_info.rle3(rec["cells"], a.rule, size=96))
            write("guns.jsonl", rec)

    # 種の供給
    def gen():
        for i, j in lib.pairs(a.pairs, a.minp_pair):
            for desc, info in lib.seeds(i, j, a.dist, (nx, ny, zb)):
                yield desc, info
    src = gen()
    buf_d = np.zeros((0, 8), np.int32); buf_i = np.zeros((0, 7), np.int32)
    total_given = 0

    def take(n):
        nonlocal buf_d, buf_i, total_given
        while len(buf_d) < n:
            try:
                d, i = next(src)
            except StopIteration:
                break
            buf_d = np.concatenate([buf_d, d]); buf_i = np.concatenate([buf_i, i])
        if a.limit:
            n = min(n, max(0, a.limit - total_given))
        d, i = buf_d[:n], buf_i[:n]
        buf_d, buf_i = buf_d[n:], buf_i[n:]
        total_given += len(d)
        return d, i

    def give(b, slots):
        d, info = take(len(slots))
        n = len(d)
        if n:
            b.place(slots[:n], d)
            b.info[slots[:n]] = info; b.active[slots[:n]] = True
        if n < len(slots):
            empty = np.full((len(slots) - n, 8), -1, np.int32)
            b.place(slots[n:], empty)
            b.active[slots[n:]] = False

    say(f"start rule={a.rule} objects={len(lib.objs)} lists={len(lib.lists)} dist={a.dist} pairs={a.pairs} minp_pair={a.minp_pair} box={nx}x{ny}x{zb} "
        f"batch=2x{a.batch} chunk={a.chunk} win={a.win} tmax={a.tmax}")
    for b in batches:
        give(b, np.arange(a.batch)); b.run_chunk()
    cnt = np.zeros(5, np.int64); per = np.zeros(a.pmax + 1, np.int64); newp = np.zeros(a.pmax + 1, np.int64)
    age_sum = 0
    t0 = time.time(); last = t0
    while any(b.active.any() for b in batches):
        for b in batches:
            st, info, meta = b.wait()
            done = np.nonzero((st != 0) & b.active)[0]
            idle = np.nonzero((st != 0) & ~b.active)[0]
            if len(done):
                sd = st[done]
                cnt += np.bincount(sd, minlength=5)
                age_sum += int((b.gen - b.birth[done]).sum())
                stl = done[sd == gungpu.ST_SETTLED]
                per += np.bincount(info[stl], minlength=a.pmax + 1)[: a.pmax + 1]
                for i in done[(sd == gungpu.ST_CAND) | (sd == gungpu.ST_LONG)]:
                    cells = np.argwhere(b.initial(i)).tolist()
                    key = hashlib.sha1(json.dumps(sorted(cells)).encode()).hexdigest()
                    if key in seen:
                        continue
                    seen.add(key)
                    rec = {"rule": a.rule, "kind": gungpu.STATUS_NAMES[int(st[i])], "gpu_period": int(info[i]),
                           "age": int(b.gen - b.birth[i]), "pair": b.info[i].tolist(),
                           "periods": [lib.objs[b.info[i][0]]["period"], lib.objs[b.info[i][1]]["period"]],
                           "box": [nx, ny, zb], "cells": cells}
                    write("candidates.jsonl", rec); stat["cand"] += 1
                    if len(pending1) < 4096:
                        pending1.append((rec, pool.submit(shape_job, (a.rule, cells, (nx, ny, zb), a.tmax + 64, a.pmax))))
                    else:
                        stat["dropped"] += 1
                for i in stl[info[stl] >= 3]:
                    p = int(info[i]); pa = lib.objs[b.info[i][0]]["period"]; pb = lib.objs[b.info[i][1]]["period"]
                    L = pa * pb // math.gcd(pa, pb)
                    if L % p == 0:
                        continue                     # 部品の周期から説明できる
                    newp[p] += 1
                    if osc_kept.get(p, 0) < a.keep_osc:
                        osc_kept[p] = osc_kept.get(p, 0) + 1
                        write("oscillators.jsonl", {"rule": a.rule, "period": p, "parts": [pa, pb], "pair": b.info[i].tolist(),
                                                    "age": int(b.gen - b.birth[i]), "cells": np.argwhere(b.initial(i)).tolist()})
            free = np.concatenate([done, idle])
            if len(free):
                give(b, free)
            b.run_chunk()
        collect()
        if time.time() - last > 60:
            el = time.time() - t0; n = int(cnt.sum())
            say(f"{n:,} 種 ({n / el:.0f}/s, 渡した {total_given:,}), 平均 {age_sum / max(1, n):.1f} 世代, "
                f"empty {cnt[1]} settled {cnt[2]} cand {cnt[3]} long {cnt[4]}, 新しい周期 {int(newp.sum())} "
                f"{ {int(p): int(newp[p]) for p in np.nonzero(newp)[0][:12]} }, "
                f"確認 {stat['shape_done']}/{stat['cand']} 別の形 {stat['unique']} 大きな箱 {stat['verified']} (銃 {stat['guns']}) "
                f"待ち {len(pending1)}+{len(pending)} 捨てた {stat['dropped']}")
            last = time.time()
    while pending1 or pending:
        collect(); time.sleep(1)
    el = time.time() - t0; n = int(cnt.sum())
    summ = {"rule": a.rule, "objects": len(lib.objs), "dist": a.dist, "seeds": n, "seconds": round(el),
            "empty": int(cnt[1]), "settled": int(cnt[2]), "cand": int(cnt[3]), "long": int(cnt[4]),
            "periods": {str(int(p)): int(per[p]) for p in np.nonzero(per)[0]},
            "new_periods": {str(int(p)): int(newp[p]) for p in np.nonzero(newp)[0]}, "stat": stat}
    json.dump(summ, open(os.path.join(a.out, "summary.json"), "w", encoding="utf-8"), indent=1, ensure_ascii=False)
    say("end " + json.dumps(summ, ensure_ascii=False)[:2000])


if __name__ == "__main__":
    main()
