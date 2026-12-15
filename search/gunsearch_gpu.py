"""3次元のグライダー銃のランダム探索（GPU で種を大量に動かし、CPU で候補を確かめる）

usage:
  python gunsearch_gpu.py OUTDIR [--rules 5,7/6 4,5/5:3 ...] [--slice 600] [--hours 8] [--cycles 0] [--box 32,32,32]
                          [--batch 16384] [--chunk 8] [--H 512] [--pmax 480] [--win 4] [--tmax 4096]
                          [--workers 2] [--pad 24] [--keep-osc 5] [--seed N] [--smin 4 --smax 8 --dmin 0.2 --dmax 0.5]
                          [--track --keep-esc 200]

仕組み（2026-12-12 に作り直した。前の版は種を 1024 世代ずつ動かしていた）
- 種はふつう 5〜35 世代で消えるか止まる。GPU で chunk 世代ごとに「決着したか」を調べ、
  決着した種の場所にはすぐ新しい種を入れる（gungpu.py）。
- 決着の種類
    empty   : 全部消えた
    settled : 周期的で、壁に何も届かない（静物・振動子が残った）
    cand    : 周期的で、壁にセルが届き続ける ＝ 銃の候補 → CPU で確かめる
    long    : tmax 世代たっても周期的にならない → これも CPU で確かめる
- CPU での確認は2段。1段目で同じ箱のまま落ち着いた形を求め、同じ形の候補をまとめる（壁に触れて
  セルを失い続けるだけのにせの候補が多いルールがあるため）。2段目で大きな箱に入れ、くり返したらすぐ止めて判定する。
- 周期 3 以上の振動子に落ち着いた種は、ルール・周期ごとに最初の keep-osc 個を oscillators.jsonl に残す（銃の部品の候補）。
- ルールを1つずつ slice 秒ずつ順番に探し、hours 時間たつまで（--cycles を指定したらその周数まで）何周もくり返す。
  「4,5/5:3」のように重みを付けると、そのルールは slice の 3 倍の時間を使う。

OUTDIR/progress.log      進み具合（調べた数、速さ、決着の内訳）
OUTDIR/summary.json      ルールごとの合計（ルールを切り替えるたびに書き直す）
OUTDIR/candidates.jsonl  cand / long の種（確認前）
OUTDIR/guns.jsonl        大きな箱でも周期的にセルを外へ出し続けた種（銃の候補）。RLE3 も OUTDIR に書き出す
OUTDIR/oscillators.jsonl 周期 3 以上の振動子になった種の例
OUTDIR/escapes.jsonl     --track のとき、壁まで何かが出ていってから決着した種の例（グライダーなどを出す種。escapes.py で調べる）
"""
import argparse
import hashlib
import json
import os
import sys
import time
import zlib
from concurrent.futures import ProcessPoolExecutor

import numpy as np

DEFAULT_RULES = ["5,7/6", "4,5/5", "5,6,7/6", "5,8/5", "2,5/5", "6,7,8/5", "8/5", "7,8/5", "6,8/5", "3,8/5"]


def shape_job(args):
    """1段目：GPU と同じ箱で落ち着いた形を求める（安い）。同じ形の候補は2段目を1回だけにする"""
    import gunverify as V
    rule, cells, box, tmax, pmax = args
    tbl = V.rule_table(rule)
    r = V.settle(V.place(cells, box), tbl, tmax, pmax)
    if r is None:
        return None
    p, k, c, t = r
    return {"key": V.shape_key(c, tbl, p), "period": p, "kill": k, "t": t}


def verify_job(args):
    """2段目：大きな箱に入れて、まだ周期的にセルを外へ出し続けるか（くり返したらすぐ止める）"""
    import gunverify as V
    rule, cells, shape, tmax, pmax = args
    r = V.verify_fast(cells, rule, shape, tmax=tmax, pmax=pmax)
    if not r:
        return None
    if r.get("long"):
        return r
    fin = r.pop("final")
    r["final_population"] = int(fin.sum())
    # 周期 3 以下では宇宙船の列は作れない（間隔が短すぎて隣どうしがぶつかる）。
    # 壁の近くにずっと生きているセルがあれば、壁までふくらんだ形が削られているだけ
    if r["period"] < 4 or V.wall_attached(fin, V.rule_table(rule), r["period"]):
        return {"wall": True, "period": r["period"], "kill_per_period": r["kill_per_period"],
                "final_population": r["final_population"]}
    r["emitted"] = [len(q) for q in V.emitted_objects(fin, rule)]
    return r


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--rules", nargs="*", default=DEFAULT_RULES)
    ap.add_argument("--slice", type=float, default=600)
    ap.add_argument("--hours", type=float, default=8)
    ap.add_argument("--cycles", type=int, default=0, help="ルールの一覧を何周したら終えるか（0 なら hours まで）")
    ap.add_argument("--box", default="32,32,32")
    ap.add_argument("--batch", type=int, default=16384, help="1つの束の種の数（束は2つを交互に使う）")
    ap.add_argument("--chunk", type=int, default=8, help="何世代ごとに決着を調べるか")
    ap.add_argument("--H", type=int, default=512, help="ハッシュを覚えておく世代数（pmax + win より大きく）")
    ap.add_argument("--pmax", type=int, default=480)
    ap.add_argument("--win", type=int, default=4, help="何世代続けて周期が合えば決着とするか")
    ap.add_argument("--tmax", type=int, default=4096, help="これより長く決着しない種は CPU で確かめる")
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--pad", type=int, default=24, help="確認用の箱を各辺この分だけ大きくする")
    ap.add_argument("--keep-osc", type=int, default=5)
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--smin", type=int, default=4, help="種の一辺（対称にする前）の最小")
    ap.add_argument("--smax", type=int, default=8, help="種の一辺（対称にする前）の最大")
    ap.add_argument("--dmin", type=float, default=0.2, help="種の密度の最小")
    ap.add_argument("--dmax", type=float, default=0.5, help="種の密度の最大")
    ap.add_argument("--track", action="store_true", help="壁まで何かが出ていった種（グライダーなどを出した種）を数える")
    ap.add_argument("--keep-esc", type=int, default=200, help="--track のとき、ルールごとに残す例の数")
    ap.add_argument("--drain-max", type=float, default=600, help="GPU の仕事が終わったあと、確認待ちを待つ秒数の上限（そのあいだ GPU は空く）")
    a = ap.parse_args()
    assert a.pmax + a.win < a.H
    # "4,5/5:3" のように書くと、そのルールの持ち時間を slice の 3 倍にする。
    # "3,6/5:8:23" のように 3 つ目に対称の番号を並べると、その対称の種だけを使う（gungpu の seed の sym。
    # 0 なし、1 x鏡映、2 x,y鏡映、3 x,y,z鏡映、4 z軸180度回転、5 y=z対角、6 x鏡映+対角。RESEARCH_LOG 29 節）
    weight = {}
    syms = {}
    rules = []
    for spec in a.rules:
        r, _, rest = spec.partition(":")
        w, _, sy = rest.partition(":")
        rules.append(r); weight[r] = float(w) if w else 1.0; syms[r] = sy or "0123456"
    a.rules = rules

    import gungpu
    import pausectl
    import ship_info

    os.makedirs(a.out, exist_ok=True)
    nx, ny, zb = map(int, a.box.split(","))
    kern = {}

    def kernels(rule):
        if rule not in kern:
            kern[rule] = gungpu.Kernels(rule, nx, ny, zb, a.smin, a.smax, a.dmin, a.dmax, syms=syms[rule])
        return kern[rule]

    batches = [gungpu.Batch(kernels(a.rules[0]), a.batch, a.H, a.chunk, a.pmax, a.win, a.tmax) for _ in range(2)]
    for b in batches:
        b.track = a.track
    vshape = (nx + 2 * a.pad, ny + 2 * a.pad, zb + 2 * a.pad)
    pool = ProcessPoolExecutor(max_workers=a.workers)
    pending = []          # 2段目（大きな箱）
    pending1 = []         # 1段目（同じ形をまとめる）
    seen = set()
    seen_shape = set()
    stat = {"cand": 0, "shape_done": 0, "unique": 0, "verified": 0, "rejected": 0, "guns": 0, "dropped": 0}
    runseed = a.seed if a.seed is not None else int(time.time())
    t_end = time.time() + a.hours * 3600
    log = open(os.path.join(a.out, "progress.log"), "a", encoding="utf-8")
    summary_path = os.path.join(a.out, "summary.json")
    summary = json.load(open(summary_path, encoding="utf-8")) if os.path.exists(summary_path) else {}
    osc_kept = {}

    def say(msg):
        line = time.strftime("%m-%d %H:%M:%S ") + msg
        print(line, flush=True); log.write(line + "\n"); log.flush()

    def write(name, rec):
        with open(os.path.join(a.out, name), "a", encoding="utf-8") as f:
            f.write(json.dumps(rec) + "\n")

    def submit2(rec):
        if len(pending) >= 256:
            stat["dropped"] += 1
            return
        job = (rec["rule"], rec["cells"], vshape, a.tmax + 8 * a.pad + 2048, 1024)
        pending.append((rec, pool.submit(verify_job, job)))

    def collect():
        for item in [x for x in pending1 if x[1].done()]:
            pending1.remove(item)
            rec, fut = item
            r = fut.result()
            stat["shape_done"] += 1
            if r is not None:
                rec["shape"] = r
                k = (rec["rule"], r["key"])
                if k in seen_shape:
                    continue
                seen_shape.add(k)
            stat["unique"] += 1
            submit2(rec)
        for item in [x for x in pending if x[1].done()]:
            pending.remove(item)
            rec, fut = item
            r = fut.result()
            stat["verified"] += 1
            if not r:
                stat["rejected"] += 1
                continue
            rec.update(r)
            if r.get("wall"):
                stat["wall"] = stat.get("wall", 0) + 1
                write("walls.jsonl", rec)
                continue
            stat["guns"] += 1
            if r.get("long"):
                say(f"★ 大きな箱でも落ち着かない種 rule {rec['rule']} cells {len(rec['cells'])}")
            else:
                say(f"★ 銃の候補 rule {rec['rule']} period {r['period']} kill/period {r['kill_per_period']} cells {len(rec['cells'])}")
                name = f"gun_{rec['rule'].replace('/', '_').replace(',', '')}_p{r['period']}_{rec['salt']}_{rec['id']}.rle3"
                open(os.path.join(a.out, name), "w", encoding="utf-8").write(ship_info.rle3(rec["cells"], rec["rule"], size=96))
            write("guns.jsonl", rec)

    say(f"start box={nx}x{ny}x{zb} soup={a.smin}..{a.smax} dens={a.dmin}..{a.dmax} batch=2x{a.batch} chunk={a.chunk} pmax={a.pmax} win={a.win} tmax={a.tmax} "
        f"verify box={vshape} runseed={runseed} rules={a.rules}"
        + (f" syms={ {r: v for r, v in syms.items() if v != '0123456'} }" if any(v != "0123456" for v in syms.values()) else ""))
    slice_no = 0
    cycle = 0
    while time.time() < t_end and not (a.cycles and cycle >= a.cycles):
        cycle += 1
        for rule in a.rules:
            if time.time() >= t_end:
                break
            K = kernels(rule)
            salt = zlib.crc32(f"{rule}|{runseed}|{slice_no}".encode()); slice_no += 1
            next_id = 0
            for b in batches:
                b.set_kernels(K)
                b.refill(np.arange(a.batch), np.arange(next_id, next_id + a.batch, dtype=np.uint32), salt)
                next_id += a.batch
                b.run_chunk()
            cnt = np.zeros(5, np.int64)            # 決着の種類ごとの数
            per = np.zeros(a.pmax + 1, np.int64)   # settled の周期ごとの数
            age_sum = 0; ncand = 0; nesc = 0; esc_kept = 0
            t0 = time.time(); last = t0
            stop = False
            while not stop:
                pz = pausectl.wait(say)             # bench.py が測っている間は止まる（止まった時間は数えない）
                if pz:
                    t0 += pz; t_end += pz; last += pz
                stop = time.time() - t0 >= a.slice * weight[rule] or time.time() >= t_end
                for b in batches:
                    st, info, meta = b.wait()
                    done = np.nonzero(st)[0]
                    if a.track and len(done):
                        ktot, kfirst, _ = b.tracked()
                        sd0 = st[done]
                        esc = done[((sd0 == gungpu.ST_EMPTY) | (sd0 == gungpu.ST_SETTLED)) & (ktot[done] > 0)]
                        nesc += len(esc)
                        for i in esc[: max(0, a.keep_esc - esc_kept)]:
                            esc_kept += 1
                            write("escapes.jsonl", {"rule": rule, "salt": salt, "id": int(b.ids[i]),
                                                    "status": gungpu.STATUS_NAMES[int(st[i])], "period": int(info[i]),
                                                    "kills": int(ktot[i]), "first_kill": int(kfirst[i]),
                                                    "age": int(b.gen - b.birth[i]), "sym_size": meta[i].tolist(),
                                                    "cells": np.argwhere(b.initial(i)).tolist()})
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
                            seen.add(key); ncand += 1
                            age = int(b.gen - b.birth[i]); p = int(info[i])
                            kind = gungpu.STATUS_NAMES[int(st[i])]
                            rec = {"rule": rule, "salt": salt, "id": int(b.ids[i]), "kind": kind, "gpu_period": p, "age": age,
                                   "sym_size": meta[i].tolist(), "box": [nx, ny, zb], "cells": cells}
                            write("candidates.jsonl", rec)
                            stat["cand"] += 1
                            if len(pending1) < 2048:
                                pending1.append((rec, pool.submit(shape_job, (rule, cells, (nx, ny, zb), a.tmax + 64, a.pmax))))
                            else:
                                stat["dropped"] += 1
                        for i in stl[info[stl] >= 3]:
                            p = int(info[i]); k = (rule, p)
                            if osc_kept.get(k, 0) < a.keep_osc:
                                osc_kept[k] = osc_kept.get(k, 0) + 1
                                write("oscillators.jsonl", {"rule": rule, "period": p, "salt": salt, "id": int(b.ids[i]),
                                                            "age": int(b.gen - b.birth[i]), "sym_size": meta[i].tolist(),
                                                            "cells": np.argwhere(b.initial(i)).tolist()})
                    if not stop:
                        if next_id + len(done) > 0xFFFFFFFF:   # 番号は 32 ビット。使い切ったら salt を変える（同じ種をくり返さない）
                            salt = zlib.crc32(f"{rule}|{runseed}|{slice_no}".encode()); slice_no += 1; next_id = 0
                        b.refill(done, np.arange(next_id, next_id + len(done), dtype=np.uint32), salt)
                        next_id += len(done)
                        b.run_chunk()
                collect()
                if time.time() - last > 60:
                    el = time.time() - t0; n = int(cnt.sum())
                    say(f"{rule}: {n} soups, {n / el:.0f}/s, 平均 {age_sum / max(1, n):.1f} 世代, "
                        f"empty {cnt[1]} settled {cnt[2]} cand {cnt[3]} long {cnt[4]}, p>=3 {int(per[3:].sum())}, "
                        + (f"外へ出た {nesc}, " if a.track else "")
                        + f"確認 {stat['shape_done']}/{stat['cand']} 別の形 {stat['unique']} 大きな箱 {stat['verified']} (銃 {stat['guns']}) "
                        f"待ち {len(pending1)}+{len(pending)} 捨てた {stat['dropped']}")
                    last = time.time()
            el = time.time() - t0; n = int(cnt.sum())
            s = summary.setdefault(rule, {"soups": 0, "seconds": 0, "empty": 0, "settled": 0, "cand": 0, "long": 0, "periods": {}})
            s["soups"] += n; s["seconds"] += round(el)
            if syms[rule] != "0123456":
                s["syms"] = syms[rule]
            if a.track:
                s["escaped"] = s.get("escaped", 0) + nesc
            for j, name in ((1, "empty"), (2, "settled"), (3, "cand"), (4, "long")):
                s[name] += int(cnt[j])
            for p in np.nonzero(per)[0]:
                s["periods"][str(p)] = s["periods"].get(str(p), 0) + int(per[p])
            json.dump(summary, open(summary_path, "w", encoding="utf-8"), indent=1, ensure_ascii=False)
            say(f"done {rule}: {n} soups in {el:.0f}s ({n / max(el, 1e-9):.0f}/s), 平均 {age_sum / max(1, n):.1f} 世代, "
                f"cand {cnt[3]} long {cnt[4]} (新しいもの {ncand})" + (f", 外へ出た {nesc}" if a.track else "") + f"; total {s['soups']}")
    # GPU の仕事が終わったあと、確認待ちを待つのは drain_max 秒まで（そのあいだ GPU は空くので）。
    # 残りは unverified.jsonl に書いておく（あとで gunverify.py などで確かめられる）
    t_drain = time.time()
    while (pending1 or pending) and time.time() - t_drain < a.drain_max:
        collect()
        time.sleep(1)
    left = pending1 + pending
    if left:
        for rec, fut in left:
            fut.cancel()
            write("unverified.jsonl", rec)
        stat["unverified"] = len(left)
        say(f"確認しきれなかった候補 {len(left)} 個を unverified.jsonl に書いた（--drain-max {a.drain_max:.0f} 秒）")
    say("end " + json.dumps({r: v["soups"] for r, v in summary.items()}) + " " + json.dumps(stat, ensure_ascii=False))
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
