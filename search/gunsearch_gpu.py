"""3次元のグライダー銃のランダム探索（GPU で種を大量に動かし、CPU の複数のコアで候補を確かめる）

usage:
  python gunsearch_gpu.py OUTDIR [--rules 5,7/6 4,5/5 ...] [--slice 600] [--hours 8]
                          [--box 48,48,64] [--T 1024] [--H 512] [--pmax 256] [--window 256]
                          [--batch 2048] [--workers 4] [--seed N]

- ルールを1つずつ slice 秒ずつ順番に探し、hours 時間たつまで何周もくり返す。
- OUTDIR/progress.log : 進み具合（調べた数、速さ、候補の数）
- OUTDIR/candidates.jsonl : GPU で「周期的で、壁にセルが届く」とされた種（確認前）
- OUTDIR/guns.jsonl : 大きな箱でも周期的にセルを外へ出し続けた種（銃の候補）。RLE3 も OUTDIR に書き出す
"""
import argparse
import hashlib
import json
import os
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np

DEFAULT_RULES = ["5,7/6", "4,5/5", "5,6,7/6", "5,8/5", "2,5/5", "6,7,8/5", "8/5", "7,8/5", "6,8/5", "3,8/5"]


def verify_job(args):
    import gunverify as V
    rule, cells, shape, T, pmax, window = args
    r = V.verify(cells, rule, shape, T=T, pmax=pmax, window=window)
    if not r:
        return None
    fin = r.pop("final")
    r["final_population"] = int(fin.sum())
    r["emitted"] = [len(q) for q in V.emitted_objects(fin, rule)]
    return r


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--rules", nargs="*", default=DEFAULT_RULES)
    ap.add_argument("--slice", type=float, default=600)
    ap.add_argument("--hours", type=float, default=8)
    ap.add_argument("--box", default="48,48,64")
    ap.add_argument("--T", type=int, default=1024)
    ap.add_argument("--H", type=int, default=512)
    ap.add_argument("--pmax", type=int, default=256)
    ap.add_argument("--window", type=int, default=256)
    ap.add_argument("--batch", type=int, default=2048)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--pad", type=int, default=24, help="確認用の箱を各辺この分だけ大きくする")
    ap.add_argument("--seed", type=int, default=None)
    a = ap.parse_args()

    import gpu3d
    import gungpu
    import ship_info

    os.makedirs(a.out, exist_ok=True)
    nx, ny, zb = map(int, a.box.split(","))
    G = gungpu.GunGPU(nx, ny, zb)
    slots = [gungpu.GunSlot(G, a.batch, a.T, a.H) for _ in range(2)]
    vshape = (nx + 2 * a.pad, ny + 2 * a.pad, zb + 2 * a.pad)
    pool = ProcessPoolExecutor(max_workers=a.workers)
    pending = []
    seen = set()
    base = int(np.random.default_rng(a.seed).integers(0, 2 ** 31))
    batch_no = 0
    t_end = time.time() + a.hours * 3600
    log = open(os.path.join(a.out, "progress.log"), "a", encoding="utf-8")

    def say(msg):
        line = time.strftime("%m-%d %H:%M:%S ") + msg
        print(line, flush=True); log.write(line + "\n"); log.flush()

    say(f"start box={nx}x{ny}x{zb} T={a.T} pmax={a.pmax} window={a.window} batch={a.batch} verify box={vshape} rules={a.rules}")
    totals = {}
    while time.time() < t_end:
        for rule in a.rules:
            if time.time() >= t_end:
                break
            masks = gpu3d.masks(rule)
            t0 = time.time(); n = 0; ncand = 0; last = t0
            seeds = []
            for k in range(2):
                slots[k].enqueue(masks, seed=base + batch_no); seeds.append(base + batch_no); batch_no += 1
            k = 0
            while True:
                hist, khist, meta = slots[k].wait()
                cands = gungpu.find_periodic(hist, khist, a.pmax, a.window)
                for i, p, kill in cands:
                    cells = np.argwhere(slots[k].initial(i)).tolist()
                    key = hashlib.sha1(json.dumps(sorted(cells)).encode()).hexdigest()
                    if key in seen:
                        continue
                    seen.add(key); ncand += 1
                    rec = {"rule": rule, "seed": seeds[k], "index": i, "sym_size": meta[i].tolist(), "gpu_period": p,
                           "gpu_kill_window": kill, "box": [nx, ny, zb], "cells": cells}
                    with open(os.path.join(a.out, "candidates.jsonl"), "a", encoding="utf-8") as f:
                        f.write(json.dumps(rec) + "\n")
                    if len(pending) < 64:
                        pending.append((rec, pool.submit(verify_job, (rule, cells, vshape, a.T + 2 * a.pmax, a.pmax, a.window))))
                n += a.batch
                done_rule = time.time() - t0 >= a.slice or time.time() >= t_end
                if not done_rule:
                    slots[k].enqueue(masks, seed=base + batch_no); seeds[k] = base + batch_no; batch_no += 1
                k ^= 1
                for item in [x for x in pending if x[1].done()]:
                    pending.remove(item)
                    rec, fut = item
                    r = fut.result()
                    if r:
                        rec.update(r)
                        say(f"★ 銃の候補 rule {rule} period {r['period']} kill/period {r['kill_per_period']} cells {len(rec['cells'])}")
                        with open(os.path.join(a.out, "guns.jsonl"), "a", encoding="utf-8") as f:
                            f.write(json.dumps(rec) + "\n")
                        name = f"gun_{rule.replace('/', '_').replace(',', '')}_p{r['period']}_{rec['seed']}_{rec['index']}.rle3"
                        open(os.path.join(a.out, name), "w", encoding="utf-8").write(ship_info.rle3(rec["cells"], rule, size=96))
                if time.time() - last > 60:
                    el = time.time() - t0
                    say(f"{rule}: {n} soups, {n / el:.0f}/s, candidates {ncand}, verifying {len(pending)}")
                    last = time.time()
                if done_rule:
                    slots[k].wait()   # もう一方のバッチも結果を待って捨てる（次のルールに切り替えるため）
                    break
            el = time.time() - t0
            totals[rule] = totals.get(rule, 0) + n
            say(f"done {rule}: {n} soups in {el:.0f}s ({n / el:.0f}/s), candidates {ncand}; total {totals[rule]}")
    for rec, fut in pending:
        r = fut.result()
        if r:
            rec.update(r)
            with open(os.path.join(a.out, "guns.jsonl"), "a", encoding="utf-8") as f:
                f.write(json.dumps(rec) + "\n")
    say("end " + json.dumps(totals))


if __name__ == "__main__":
    main()
