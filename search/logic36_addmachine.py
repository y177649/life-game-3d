"""3,6/5：「カウンター 0 の数をカウンター 1 に足して止まる」機械（命令 2 つ：0 = dec 0, H, 1 と 1 = inc 1, 0）の、小さな配線を作る。
logic36_compile.py の一般の配線から、命令を共用するための選択の回路を省いたもの。1 コマを短くして、丸ごと世代ごとに計算できるようにする。
  U_j = ¬状態 j。S_j = ¬U_j。START が U_0 を消して始まる
  S_0 が NT を消す → 判定 T が通る。V = ¬(U_0 ∨ ¬T)（0 でない）：次のコマで -1、2 コマあとに命令 1。Z = ¬(U_0 ∨ T)（0）：止まった合図
  入り口 l を空ける列 X = ¬(R' ∨ 命令でない)。R は長さ N 枠の輪で、型（どの枠を空けるか）を持ち続ける
usage: python -X utf8 logic36_addmachine.py DIR N 種 秒 範囲 出力.pkl"""
import pickle
import sys
import time

import numpy as np

from logic36 import GP
from logic36_circuit import DD
from logic36_compile import Net, module, only_checked

PROG = [("dec", 0, "H", 1), ("inc", 1, 0)]


def build(o, N, seed, span):
    rng = np.random.default_rng(seed); net = Net(N, rng); L, inp, own, pat = module(o); only_checked(); F = N * GP; D = (F - 3000) / 2.1; net.pat, net.regs, net.prog, net.base = pat, [0, 1], PROG, {}; net.cache = net.arrays()
    tc = {0: D, 1: D + 3000}                                                # U_0 と U_1 が 0、判定が D、V が 2D。入り口 A は ±1 の約 2900 世代前に決まるので、F >= 2D + 2900 とする
    for r in (0, 1):
        for _ in range(1000):
            Q = np.array([rng.integers(-span // 2, span // 2), rng.integers(-span // 2, span // 2), 1100 + rng.integers(-300, 300)]); t = int(tc[r] + rng.integers(0, 48)); new = {f"{k}.{r}": (d, a + t, np.asarray(q) + Q) for k, (d, a, q) in {**inp, **own}.items()}; ks = list(new)
            if net.free(new, [(a, b) for a in ks for b in ks]):
                break
        else:
            raise RuntimeError("カウンターが置けない")
        net.base[r] = (Q.tolist(), t)
        for k, l in new.items():
            net.put(k, l, 0)
    def gun(nm, t):
        for _ in range(100000):
            l = (DD[rng.integers(6)], int(t + rng.integers(-480, 480)), rng.integers(-span, span, 3))
            if net.free({nm: l}, []):
                net.put(nm, l, 0); return
        raise RuntimeError(f"置けない {nm}")
    gun("U0", 0); gun("U1", 0); net.gate("S0", "U0"); net.gate("S1", "U1"); net.under("START", "U0"); net.under("NT0", "T.0"); net.under("NT1", "T.1"); net.gate("NQ0", "T.0", (25, 150)); gun("V0", 2 * D); net.gate("NV", "V0"); gun("Z0", 2 * D)
    todo = [("S1", "U0", 1), ("V0", "U1", 2), ("S0", "NT0", 0), ("NQ0", "V0", 0), ("U0", "V0", 0), ("U0", "Z0", 0), ("T.0", "Z0", 0)]
    for r, s, src, adv in ((0, "-", "NV", 1), (1, "+", "U1", 0)):
        for l, v in pat[s].items():
            if v:
                x = f"X{l}{s}"; net.under(x, f"{l}.{r}"); gun(f"R{l}{s}", net.L[x][1] - D); net.gate(f"R'{l}{s}", f"R{l}{s}"); todo += [(f"R'{l}{s}", x, 0), (f"R'{l}{s}", f"R{l}{s}", 1), (src, x, adv)]
    return net, todo


if __name__ == "__main__":
    o, N, seed, sec, span, out = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), float(sys.argv[4]), int(sys.argv[5]), sys.argv[6]; t0 = time.time(); net, todo = build(o, N, seed, span); n0 = len(net.L); todo.sort(key=lambda x: net.L[x[1]][1] + GP * N * x[2] - net.L[x[0]][1]); bad = []
    for a, b, adv in todo:                                                  # 時間の余裕が少ない所から
        n, trial, msg = net.connect(a, b, adv, time.time() + sec / 6)
        if n is None:
            bad.append((a, b, adv, int((net.L[b][1] - net.L[a][1] + GP * N * adv) / 20)))
            if time.time() - t0 > sec or len(bad) >= 4:
                break
    print("N", N, "種", seed, "範囲", span, "列", n0, "→", len(net.L), "つなぐ所", len(todo), "失敗", bad, round(time.time() - t0), "秒", flush=True)
    if not bad:
        pickle.dump(dict(L=net.L, kill=net.kill, ev=net.ev, N=N, prog=PROG, base=net.base, pat=net.pat, regs=net.regs), open(out, "wb")); print("★ できた", out)
