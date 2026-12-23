"""3,6/5：カウンター 3 個以上の機械の配置を作る。配線は logic36_compile.py、検査は logic36_layout_proof.py の check と logic36_logic.py の netlist をそのまま使う。
  copy：A を 1 減らすたびに B と C を 1 ずつ増やし、A が 0 なら止まる（カウンター 3 個）
  mul ：C に A×B を足す。D は補助で、B の数を戻すのに使う（カウンター 4 個、入れ子のくり返し）
usage: python -X utf8 logic36_more.py wire 出力先 機械 N 種 CPU秒 [範囲]     合格した配置だけを 出力先/機械_N_種_範囲.json.gz に保存する
       python -X utf8 logic36_more.py info 置き方 はじめの数,… [コマの数の上限]    検査をやり直し、論理の計算（命令表をじかに読む計算とも比べる）と、止まった合図が見える世代
       python -X utf8 logic36_more.py watch 置き方 はじめの数,… コマの数 記録.json    logic36_delta.py の途中の形を見張り、合図が見える時間になったら写して logic36_halt.py で調べる。結果は 記録_halt.out"""
import json
import os
import shutil
import subprocess
import sys
import time

import numpy as np

import logic36_fuzz as FZ
import logic36_logic as LG
import logic36_r110 as R
from logic36 import GP, P
from logic36_layout_proof import check, settle

MACHINES = {"copy": [("dec", 0, "H", 1), ("inc", 1, 2), ("inc", 2, 0)],
            "mul": [("dec", 0, "H", 1), ("dec", 1, 4, 2), ("inc", 2, 3), ("inc", 3, 1), ("dec", 3, 0, 5), ("inc", 1, 4)]}


def halt_window(D, n0, F):
    """(列 Z の名前, 最初と最後の合図の宇宙船が、最後の衝突の 20 目盛り先を通る世代, 止まるコマ)。logic36_halt.py は 4〜40 目盛り先を見る"""
    T0 = int(min(D["L"][c][1] + P * kb + GP * m for a, ka, c, kb, m in D["kill"] if a == "START")) - 800; ix, S, al = LG.simulate(D, n0, F, 1 << 60); out = []
    for j, i in enumerate(D["prog"]):
        if i[0] == "dec" and i[2] == "H":
            n = f"Z{j}"; s = S[al[ix[n]] & (S >= 0)]; k = max(x[3] for x in D["kill"] if x[2] == n)
            if len(s):
                out.append((n, *(int(D["L"][n][1] + GP * int(v) + P * (k + 20) - T0) for v in (s.min(), s.max())), sorted(set((s // D["N"]).tolist()))))
    return out


if __name__ == "__main__":
    if sys.argv[1] == "wire":
        out, name, N, seed, sec = sys.argv[2], sys.argv[3], int(sys.argv[4]), int(sys.argv[5]), float(sys.argv[6]); span = int(sys.argv[7]) if len(sys.argv) > 7 else 1500; FZ.setup(); t = time.time()
        try:
            D, bad, s, part = FZ.wire(MACHINES[name], N, seed, sec, span)
        except RuntimeError as e:
            print(name, N, seed, span, "配線できない", e, round(time.time() - t), "秒", flush=True); sys.exit()
        if D is None:
            print(name, N, seed, span, "配線できない", bad, "列", len(part["L"]), round(time.time() - t), "秒", flush=True); sys.exit()
        c, n = check(FZ.DIR, D)[0], LG.netlist(D); ok = not c and not n; print(name, N, seed, span, "★ check と netlist に合格" if ok else f"不合格 {c[:4]} {n[:4]}", "列", len(D["L"]), "衝突", len(D["kill"]), round(time.time() - t), "秒", flush=True)
        if ok:
            FZ.save(D, f"{out}/{name}_{N}_{seed}_{span}.json.gz")
    elif sys.argv[1] == "watch":
        path, n0, F, rec = sys.argv[2:6]; R.init(FZ.DIR); (n, lo, hi, _), = halt_window(settle(LG.read_layout(path)), [int(x) for x in n0.split(",")], int(F)); assert n == "Z0"; base = rec[:-5]; print("合図が見える世代", lo, hi, flush=True)      # logic36_halt.py は列 Z0 だけを見る
        while True:
            time.sleep(20)
            try:
                g = json.load(open(rec))["gens"]
            except OSError:
                continue
            assert g < hi - 1500, f"見える時間を過ぎた {g}"
            if g > lo + 1000:                                               # 途中の形は、書き終えてから名前を変えて置かれるので、いつ写してもよい
                shutil.copy(base + "_now.npz", base + "_halt.npz"); r = subprocess.run([sys.executable, "-X", "utf8", "logic36_halt.py", FZ.DIR, path, n0, F, base + "_start.npy", base + "_halt.npz"], capture_output=True, text=True, encoding="utf8"); open(base + "_halt.tmp", "w", encoding="utf8").write(r.stdout + r.stderr); os.replace(base + "_halt.tmp", base + "_halt.out"); print(r.stdout, r.stderr[-500:], flush=True); break
    else:
        R.init(FZ.DIR); D = LG.read_layout(sys.argv[2]); n0 = [int(x) for x in sys.argv[3].split(",")]; F = int(sys.argv[4]) if len(sys.argv) > 4 else 60; bad, st, _ = check(FZ.DIR, D); nl = LG.netlist(D); print("check", "★ 合格" if not bad else bad[:5], "netlist", "★ 合格" if not nl else nl[:5], st, "N", D["N"])
        D = settle(D); end, log = LG.simulate(D, n0, F); regs = sorted(D["regs"]); ops, c, h = FZ.direct(D["prog"], dict(zip(regs, n0)), F)
        a, b = sorted((f, r, o) for f, r, o, *_ in log if o), sorted(ops); print("はじめ", n0, "終わり", end, "±1 の列と数が、命令表をじかに読む計算と", "★ 一致" if a == b and end == [c[r] for r in regs] else f"違う {a} {b} {c}", "止まる", h, "合図が見える世代", halt_window(D, n0, F))
