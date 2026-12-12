"""グライダーを静物・振動子（objlib.py の一覧）に、向き・位相・位置を総当たりで当てる（GPU）。

調べたいこと: 触媒が元に戻り、グライダーの行き先が変わる反応（reflector）、2 つ以上に増える反応（splitter）。
どちらも銃を組み立てる部品になる（グライダーが消えて触媒が戻る反応＝eater も数える）。

仕組み
- 触媒（部品 i、向き v、位相 φ）は箱の真ん中に固定する。グライダーは +y+z へ進む向きに固定し、
  横の位置（x と y−z）と位相（4 通り）を、通り道が触媒の足跡から距離 dist 以内を通るものすべて試す。
  最初のグライダーは触媒の足跡から gap 以上離す。
- GPU で決着まで動かし、(1) 最後の盤面のハッシュが「触媒だけ」のどれかの位相と同じか、(2) 壁で消えたセルの合計、
  (3) 最初に消えた年齢 を記録する（gungpu.Batch.track）。
- 触媒が戻り、何かが外へ出て、最初に消えた年齢が「グライダーがそのまま進んだとき」と違えば、
  グライダーが曲げられた候補。端のない空間で動かし直して、出ていった物体の数と向きを調べる（CPU）。
- 周期的で壁にセルが届き続けるもの（cand）は、gunsearch_gpu.py と同じく銃の候補として確かめる。

usage:
  python glidehit_gpu.py LIB.json OUTDIR --rule 4,5/5 [--minp 1] [--dist 2] [--gap 3] [--limit N] [--count]

OUTDIR/progress.log, reactions.jsonl（曲げられた・増えた反応）, candidates.jsonl, guns.jsonl, summary.json
"""
import argparse
import hashlib
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import satparts as P                     # noqa: E402
from collide_gpu import Library, enc     # noqa: E402


def dilate(cells, r):
    k = np.arange(-r, r + 1)
    cube = np.stack(np.meshgrid(k, k, k, indexing="ij"), -1).reshape(-1, 3)
    return np.unique((np.asarray(cells)[:, None, :] + cube[None]).reshape(-1, 3), axis=0)


def load_ship(path, rule, index=0):
    """escapes.py の結果（JSON）から、そのルールでよく出た宇宙船のセルを取り出す（index 番目に多いもの）"""
    E = json.load(open(path, encoding="utf-8"))
    return [tuple(c) for c in E[rule]["ships"][index]["example"]]


class Shots:
    """グライダー（宇宙船）の撃ち方（触媒ごと）を作る。
    宇宙船は向きをそろえる（動かない軸を x、進む向きを +y, +z）。斜め (0,k,k) と軸方向 (0,0,k) の宇宙船を扱う。"""

    def __init__(self, lib, box, dist=2, gap=3, margin=2, ship=None):
        self.lib, self.box, self.dist, self.gap, self.margin = lib, np.array(box), dist, gap, margin
        g = P.Glider(lib.rule, ship)
        self.g, self.p, self.d = g, g.p, np.array(g.d)
        k = int(np.gcd.reduce(self.d[self.d != 0]))
        self.u = self.d // k                         # 進む向きの最小の一歩
        assert tuple(self.u) in ((0, 1, 1), (0, 0, 1)), f"この向きの宇宙船は扱わない: {g.d}"
        self.frames = [np.array(sorted(f), np.int64) for f in g.frames]
        self.gshift = -np.min([f.min(0) for f in self.frames], 0)
        self.gid = []
        for f in self.frames:
            self.gid.append(len(lib.lists)); lib.lists.append((f + self.gshift).tolist())
        self.fmin = np.array([f.min(0) for f in self.frames]); self.fmax = np.array([f.max(0) for f in self.frames])

    def base(self, i, v):
        F = self.lib.foot[i][v]
        return (self.box - (F.max(0) + 1)) // 2

    def lat(self, c):
        """進む向きに沿って変わらない横の座標（斜めなら y−z、軸方向なら y）"""
        c = np.asarray(c)
        return c[..., 1] - c[..., 2] if self.u[1] else c[..., 1]

    def first_kill(self, tau, off):
        """宇宙船だけが進んだとき、最初に壁で消える年齢（tau: (n,)、off: (n, 3)。+y, +z へ進むので上の壁だけ見ればよい）"""
        NX, NY, NZ = self.box
        T0 = np.full(len(tau), -1, np.int64)
        tmax = self.p * (int(max(NY, NZ)) + 8) // max(1, int(self.d.max())) + 4 * self.p
        for t in range(1, tmax):
            k = tau + t; f = k % self.p
            hi = self.fmax[f] + (k // self.p)[:, None] * self.d[None] + off
            hit = (T0 < 0) & ((hi[:, 1] >= NY - 1) | (hi[:, 2] >= NZ - 1))
            T0[hit] = t
            if (T0 >= 0).all():
                break
        return T0

    def shots(self, i, v):
        """部品 i・向き v に当てる宇宙船: τ (n,)、off (n, 3)、T0 (n,)。
        置き方 off = (l1, l2, 0) + s·u。横 (l1, l2) ごとに、通り道が足跡から距離 dist 以内を通るなら、
        足跡から gap 以上離れている最後の s から撃つ。
        「off + c が D に入るセル c がある」を「off が D − c（差の集合）に入る」に言い換えて、置き方ごとに
        宇宙船のセルを足さずに調べる（180 セルの宇宙船で 1 秒に 1,100 個しか作れず、GPU が待っていた）"""
        F = self.lib.foot[i][v] + self.base(i, v)
        Dc = dilate(F, self.dist); Gc = dilate(F, self.gap - 1)
        lo, hi = F.min(0), F.max(0)
        fx0, fx1 = self.fmin[:, 0].min(), self.fmax[:, 0].max()
        l1s = np.arange(lo[0] - self.dist - fx1, hi[0] + self.dist - fx0 + 1)
        qF = self.lat(F); allf = np.concatenate(self.frames); qf = self.lat(allf)
        w = 2 * self.dist + 1
        l2s = np.arange(qF.min() - qf.max() - w, qF.max() - qf.min() + w + 1)
        ss = np.arange(lo[2] - 2 * (self.gap + int(np.ptp(allf[:, 2]))) - 8 - (int(np.ptp(qF)) + w if self.u[1] else 0), hi[2] + 3)
        A, L2, S_ = np.meshgrid(l1s, l2s, ss, indexing="ij")
        eo = enc((np.stack([A, L2, np.zeros_like(A)], -1) + S_[..., None] * self.u).reshape(-1, 3))
        shp = (len(l1s), len(l2s), len(ss))
        taus, offs = [], []
        for tau, fr in enumerate(self.frames):
            hitD = np.isin(eo, enc((Dc[:, None, :] - fr[None]).reshape(-1, 3))).reshape(shp).any(2)
            hitG = np.isin(eo, enc((Gc[:, None, :] - fr[None]).reshape(-1, 3))).reshape(shp)
            j0 = np.argmax(hitG, 2)
            ok = hitD & hitG.any(2) & (j0 > 0)
            a, b = np.nonzero(ok)
            o = np.stack([l1s[a], l2s[b], np.zeros(len(a), np.int64)], 1) + ss[j0[a, b] - 1][:, None] * self.u
            c = o[:, None, :] + fr[None]
            inside = ((c >= self.margin) & (c < self.box - self.margin)).all(2).all(1)
            o = o[inside]
            taus.append(np.full(len(o), tau)); offs.append(o)
        tau = np.concatenate(taus); off = np.concatenate(offs)
        return tau, off, self.first_kill(tau, off)

    def seeds(self, i):
        """部品 i のすべての向き・位相・撃ち方。desc (n, 8)、info (n, 8) = (i, v, φ, τ, ox, oy, oz, T0)"""
        gid = np.array(self.gid)
        for v, vph in enumerate(self.lib.cells[i]):
            b = self.base(i, v)
            tau, off, T0 = self.shots(i, v)
            n = len(tau)
            if n == 0:
                continue
            for ph in range(len(vph)):
                desc = np.empty((n, 8), np.int32); info = np.empty((n, 8), np.int32)
                desc[:, 0] = self.lib.var[i][v][ph]; desc[:, 1:4] = b
                desc[:, 4] = gid[tau]; desc[:, 5:8] = off - self.gshift
                info[:, 0] = i; info[:, 1] = v; info[:, 2] = ph; info[:, 3] = tau; info[:, 4:7] = off; info[:, 7] = T0
                yield desc, info


def turn_job(args):
    """端のない空間で動かし直す。触媒が（位相がずれてもよい）戻り、残りが進む物体だけになるか"""
    rule, phases, ph, glider, steps = args
    S, B = P.parse(rule)
    q = len(phases)
    s = set(map(tuple, phases[ph])) | set(map(tuple, glider))
    for _ in range(steps):
        s = P.life(s, S, B)
    for k in range(q):
        E = set(map(tuple, phases[k]))
        if not E <= s:
            continue
        rest = s - E
        objs = []
        for grp in P.clusters(rest):
            m = P.motion(grp, S, B)
            if not m:
                break
            objs.append({"period": m[0], "move": list(m[1]), "cells": len(grp)})
        else:
            return {"ok": True, "shift": (k - (ph + steps)) % q, "objects": objs}
    return {"ok": False}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("lib")
    ap.add_argument("out")
    ap.add_argument("--rule", required=True)
    ap.add_argument("--minp", type=int, default=1)
    ap.add_argument("--maxcells", type=int, default=200)
    ap.add_argument("--dist", type=int, default=2)
    ap.add_argument("--gap", type=int, default=3)
    ap.add_argument("--box", default="32,32,32")
    ap.add_argument("--batch", type=int, default=32768)
    ap.add_argument("--chunk", type=int, default=2)
    ap.add_argument("--H", type=int, default=512)
    ap.add_argument("--pmax", type=int, default=480)
    ap.add_argument("--win", type=int, default=4)
    ap.add_argument("--tmax", type=int, default=4096)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--drain-max", type=float, default=300, help="種を流し終えたあと、CPU の確認を待つ秒数の上限")
    ap.add_argument("--pad", type=int, default=24)
    ap.add_argument("--steps", type=int, default=240, help="CPU で動かし直す世代数")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--count", action="store_true")
    ap.add_argument("--ship", default=None, help="escapes.py の結果の JSON。そのルールでいちばん多く出た宇宙船を撃つ（省くと satparts.GLIDERS）")
    ap.add_argument("--ship-index", type=int, default=0)
    ap.add_argument("--only-new", default=None, help="前の一覧（JSON）。それになかった触媒だけを調べる")
    ap.add_argument("--shuffle", type=int, default=None, help="触媒を調べる順番をこの乱数の種で混ぜる（--limit と使う）")
    a = ap.parse_args()
    nx, ny, zb = map(int, a.box.split(","))
    lib = Library(a.lib, a.rule, a.minp, a.maxcells)
    cats = list(range(len(lib.objs)))
    if a.only_new:
        lib.mark_new(a.only_new)
        cats = [i for i in cats if lib.new[i]]
        print(f"前の一覧になかった触媒: {len(cats)} 種類", flush=True)
    if a.shuffle is not None:                    # --limit で途中までしか調べないとき、前のほうの触媒ばかりにならないように
        np.random.default_rng(a.shuffle).shuffle(cats)
    ship = load_ship(a.ship, a.rule, a.ship_index) if a.ship else None
    sh = Shots(lib, (nx, ny, zb), a.dist, a.gap, ship=ship)
    print(f"宇宙船: 周期 {sh.p}、移動 {tuple(sh.d)}、{len(sh.g.cells)} セル", flush=True)
    print(f"{a.rule}: 触媒 {len(lib.objs)} 種類（周期 {[o['period'] for o in lib.objs]}）", flush=True)
    if a.count:
        tot = 0
        for i in cats:
            n = sum(len(d) for d, _ in sh.seeds(i)); tot += n
            print(f"  {i}（周期 {lib.objs[i]['period']}、{lib.objs[i]['pop_min']} セル）: {n:,}")
        print(f"種の数 {tot:,}")
        return

    import gungpu
    import pausectl
    import ship_info
    from gunsearch_gpu import shape_job, verify_job

    os.makedirs(a.out, exist_ok=True)
    K = gungpu.Kernels(a.rule, nx, ny, zb)
    log = open(os.path.join(a.out, "progress.log"), "a", encoding="utf-8")

    def say(msg):
        line = time.strftime("%m-%d %H:%M:%S ") + msg
        print(line, flush=True); log.write(line + "\n"); log.flush()

    def write(name, rec):
        with open(os.path.join(a.out, name), "a", encoding="utf-8") as f:
            f.write(json.dumps(rec) + "\n")

    # 触媒だけのときのハッシュ（向きごとに、すべての位相）
    nv = [(i, v) for i in range(len(lib.objs)) for v in range(len(lib.cells[i]))]
    nb = (len(nv) + 31) // 32 * 32
    b0 = gungpu.Batch(K, nb, a.H, 1, a.pmax, a.win, a.tmax)
    b0.set_lists(lib.lists)
    desc = np.full((nb, 8), -1, np.int32)
    for s, (i, v) in enumerate(nv):
        desc[s, 0] = lib.var[i][v][0]; desc[s, 1:4] = sh.base(i, v)
    b0.place(np.arange(nb), desc)
    qmax = max(o["period"] for o in lib.objs)
    for _ in range(qmax + 1):
        b0.run_chunk(); b0.wait()
    hist, _ = b0.history()
    hset = {}
    for s, (i, v) in enumerate(nv):
        q = lib.objs[i]["period"]
        hset[(i, v)] = {int(hist[s, (age - 1) % a.H]) for age in range(1, q + 1)}
    del b0
    say(f"start rule={a.rule} catalysts={len(lib.objs)} variants={len(nv)} dist={a.dist} gap={a.gap} box={nx}x{ny}x{zb}")

    batches = [gungpu.Batch(K, a.batch, a.H, a.chunk, a.pmax, a.win, a.tmax) for _ in range(2)]
    for b in batches:
        b.set_lists(lib.lists); b.track = True
        b.info = np.full((a.batch, 8), -1, np.int32); b.active = np.zeros(a.batch, bool)
    vshape = (nx + 2 * a.pad, ny + 2 * a.pad, zb + 2 * a.pad)
    pool = ProcessPoolExecutor(max_workers=a.workers)
    pend_turn, pend1, pend2, seen, seen_shape = [], [], [], set(), set()
    cnt = {"empty": 0, "settled": 0, "cand": 0, "long": 0, "eater": 0, "pass": 0, "turn": 0, "broken": 0}
    out = {"checked": 0, "ok": 0, "reflect": 0, "split": 0, "same": 0, "guns": 0, "dropped": 0}

    def gen():
        for i in cats:
            yield from sh.seeds(i)
    src = gen()
    buf_d = np.zeros((0, 8), np.int32); buf_i = np.zeros((0, 8), np.int32)
    given = 0

    def take(n):
        nonlocal buf_d, buf_i, given
        while len(buf_d) < n:
            try:
                d, i = next(src)
            except StopIteration:
                break
            buf_d = np.concatenate([buf_d, d]); buf_i = np.concatenate([buf_i, i])
        if a.limit:
            n = min(n, max(0, a.limit - given))
        d, i = buf_d[:n], buf_i[:n]
        buf_d, buf_i = buf_d[n:], buf_i[n:]
        given += len(d)
        return d, i

    def give(b, slots):
        d, info = take(len(slots)); n = len(d)
        if n:
            b.place(slots[:n], d); b.info[slots[:n]] = info; b.active[slots[:n]] = True
        if n < len(slots):
            b.place(slots[n:], np.full((len(slots) - n, 8), -1, np.int32)); b.active[slots[n:]] = False

    def obj_phases(i, v):
        bb = sh.base(i, v)
        return [(c + bb).tolist() for c in lib.cells[i][v]]

    def glider_cells(info):
        tau, o = int(info[3]), np.array(info[4:7])  # noqa: E741
        return (sh.frames[tau] + o).tolist()

    def collect():
        for item in [x for x in pend_turn if x[1].done()]:
            pend_turn.remove(item)
            rec, fut = item
            r = fut.result(); out["checked"] += 1
            if not r["ok"]:
                continue
            out["ok"] += 1
            rec.update(r)
            moves = [tuple(o["move"]) for o in r["objects"]]
            same = [m for m in moves if m == tuple(sh.g.d)]
            if len(moves) >= 2:
                out["split"] += 1; tag = "split"
            elif len(moves) == 1 and not same:
                out["reflect"] += 1; tag = "reflect"
            else:
                out["same"] += 1; tag = "same"
            rec["tag"] = tag
            write("reactions.jsonl", rec)
            if tag != "same" and out[tag] <= 50:
                say(f"★ {tag}: 触媒 {rec['info'][0]}（周期 {rec['period']}）出ていく物体 {r['objects']} 位相のずれ {r['shift']}")
        for item in [x for x in pend1 if x[1].done()]:
            pend1.remove(item)
            rec, fut = item
            r = fut.result()
            if r is not None:
                if r["key"] in seen_shape:
                    continue
                seen_shape.add(r["key"]); rec["shape"] = r
            pend2.append((rec, pool.submit(verify_job, (a.rule, rec["cells"], vshape, a.tmax + 8 * a.pad + 2048, 1024))))
        for item in [x for x in pend2 if x[1].done()]:
            pend2.remove(item)
            rec, fut = item
            r = fut.result()
            if not r:
                continue
            rec.update(r)
            if r.get("wall"):
                out["wall"] = out.get("wall", 0) + 1; write("walls.jsonl", rec); continue
            out["guns"] += 1
            say(f"★ 銃の候補 {rec.get('period')} {rec['info']}")
            write("guns.jsonl", rec)
            if not r.get("long"):
                name = f"gun_{a.rule.replace('/', '_').replace(',', '')}_p{r['period']}_{out['guns']}.rle3"
                open(os.path.join(a.out, name), "w", encoding="utf-8").write(ship_info.rle3(rec["cells"], a.rule, size=96))

    for b in batches:
        give(b, np.arange(a.batch)); b.run_chunk()
    t0 = time.time(); last = t0; n_done = 0
    while any(b.active.any() for b in batches):
        pz = pausectl.wait(say)                 # bench.py が測っている間は止まる
        if pz:
            t0 += pz; last += pz
        for b in batches:
            st, info, meta = b.wait()
            ktot, kfirst, hlast = b.tracked()
            done = np.nonzero((st != 0) & b.active)[0]
            idle = np.nonzero((st != 0) & ~b.active)[0]
            n_done += len(done)
            for s in done:
                sv = int(st[s]); inf = b.info[s]
                if sv == gungpu.ST_EMPTY:
                    cnt["empty"] += 1; continue
                if sv in (gungpu.ST_CAND, gungpu.ST_LONG):
                    cnt["cand" if sv == gungpu.ST_CAND else "long"] += 1
                    cells = np.argwhere(b.initial(s)).tolist()
                    key = hashlib.sha1(json.dumps(sorted(cells)).encode()).hexdigest()
                    if key not in seen and len(pend1) < 4096:
                        seen.add(key)
                        rec = {"rule": a.rule, "kind": gungpu.STATUS_NAMES[sv], "info": inf.tolist(), "cells": cells}
                        write("candidates.jsonl", rec)
                        pend1.append((rec, pool.submit(shape_job, (a.rule, cells, (nx, ny, zb), a.tmax + 64, a.pmax))))
                    continue
                cnt["settled"] += 1
                i, v = int(inf[0]), int(inf[1])
                if int(hlast[s]) not in hset[(i, v)]:
                    cnt["broken"] += 1; continue
                if ktot[s] == 0:
                    cnt["eater"] += 1; continue
                if kfirst[s] == inf[7]:
                    cnt["pass"] += 1; continue
                cnt["turn"] += 1
                if len(pend_turn) >= 20000:
                    out["dropped"] += 1; continue
                rec = {"rule": a.rule, "info": inf.tolist(), "period": lib.objs[i]["period"], "kills": int(ktot[s]),
                       "first_kill": int(kfirst[s]), "catalyst": obj_phases(i, v)[int(inf[2])], "glider": glider_cells(inf)}
                pend_turn.append((rec, pool.submit(turn_job, (a.rule, obj_phases(i, v), int(inf[2]), rec["glider"], a.steps))))
            free = np.concatenate([done, idle])
            if len(free):
                give(b, free)
            b.run_chunk()
        collect()
        if time.time() - last > 60:
            el = time.time() - t0
            say(f"{n_done:,} 種 ({n_done / el:.0f}/s, 渡した {given:,}) {cnt} 確認 {out} 待ち {len(pend_turn)}+{len(pend1)}+{len(pend2)}")
            last = time.time()
    t_drain = time.time()
    while (pend_turn or pend1 or pend2) and time.time() - t_drain < a.drain_max:
        collect(); time.sleep(1)
    left = [("turn", x) for x in pend_turn] + [("shape", x) for x in pend1] + [("verify", x) for x in pend2]
    if left:
        # 全部を待つと GPU が長く止まる。残りは書き出して終える
        for q, (rec, fut) in left:
            fut.cancel(); write("unverified.jsonl", dict(rec, queue=q))
        out["unverified"] = len(left)
        say(f"確認しきれなかった候補 {len(left)} 個を unverified.jsonl に書いた（--drain-max {a.drain_max:.0f} 秒）")
    summ = {"rule": a.rule, "catalysts": len(lib.objs), "seeds": n_done, "seconds": round(time.time() - t0), "count": cnt, "out": out}
    json.dump(summ, open(os.path.join(a.out, "summary.json"), "w", encoding="utf-8"), indent=1, ensure_ascii=False)
    say("end " + json.dumps(summ, ensure_ascii=False))
    if left:
        # 走っている確認を待たずに終える。終わらせたワーカーへの送り出しが、終了するときに「handle is closed」を
        # 標準エラーに出す（害はない）ので、ここから先の標準エラーは捨てる。結果はすべて書き終えている
        sys.stderr.flush()
        sys.stderr = open(os.devnull, "w")
        for proc in list(getattr(pool, "_processes", {}).values()):
            proc.terminate()
        pool.shutdown(wait=False, cancel_futures=True)


if __name__ == "__main__":
    main()
