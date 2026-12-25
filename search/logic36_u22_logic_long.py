"""3,6/5：万能機械 U22 の回路の論理の計算を、長い入力でもできるようにしたもの。規則は logic36_logic.py の simulate と同じ。
simulate は全部のコマの枠を一度に持つので、番号 323（45,261 コマ）ではメモリに入らない。ここでは、最近の 16 コマだけを輪のように使い回す。セルの計算ではない。
usage: python -X utf8 logic36_u22_logic_long.py R0,…,R7 [--save]   --save で runs/logic_3-6-5_u22_logic_runs.json に足す（同じ入力があれば置き換える）"""
import json
import sys
import time

import numba as nb
import numpy as np

from logic36 import GP, P
from logic36_layout_proof import settle
from logic36_logic import CLEAR, INS, OPW, phases, read_layout, reference

W = 16                                                                      # 覚えておくコマの数


@nb.njit
def go(E, al, cnt, ins, pat, start, ahead, g0, g1, ops, hit):
    """E：1 コマぶんの事象 (コマのずれ, 時刻, 種類, 列, 列かカウンター, φ, w)。種類 0 = 衝突、1 = 0 の判定、2 = ±1 の終わり。返り値：(0 なら正常, コマ, ±1 の回数)"""
    K = al.shape[2]; no = 0
    for g in range(g0, g1):
        f = g + ahead; al[:, f % W, :] = True; al[start, f % W, :] = f == 0
        for q, _, kind, a, b, p, w in E:
            f = g - q
            if f < -3:
                continue
            if kind == 0:
                if f - w >= -3 and al[a, (f - w) % W, p]:
                    al[b, f % W, p] = False
            elif kind == 1:
                if al[a, f % W, p]:
                    hit[b, f % W] = f
                if cnt[b] == 0:
                    al[a, f % W, p] = False
            else:
                now = np.empty((len(ins[b]), K), np.bool_)
                for j in range(len(ins[b])):
                    now[j] = al[ins[b, j], f % W]
                if now.all():
                    continue
                o = 0 if np.array_equal(now, pat[0]) else 1 if np.array_equal(now, pat[1]) else -1
                if o < 0:
                    return 1, g, no                                         # 型と違う空き
                cnt[b] += 1 - 2 * o
                if cnt[b] < 0:
                    return 2, g, no
                if hit[b, f % W] == f:
                    return 3, g, no                                         # ±1 と 0 の判定が重なる
                if no < len(ops):
                    ops[no] = 100 * o + b
                no += 1
    return 0, g1, no


def table(prog, start):
    """命令表をそのまま実行する：(終わりの値, 命令の数, コマの数, 使った命令の種類, ±1 の列)"""
    c, tr, j = reference(prog, start, 10 ** 7); assert j == "H"; m, k, ops = list(start), 0, []
    for i in tr:
        q = prog[i]; w = q[0] == "dec" and m[q[1]] > 0; k += 2 if w else 1
        if q[0] == "inc" or w:
            ops.append((0 if q[0] == "inc" else 100) + q[1]); m[q[1]] += 1 if q[0] == "inc" else -1
    return c, len(tr), k, len(set(tr)), ops


def circuit(D, start, frames, nops, drop=None):
    """回路を frames コマ動かす。drop：消してみる衝突の番号（誤りを見つける力の確かめ用）"""
    PH = phases(D); K = len(PH); L = D["L"]; nm = list(L); ix = {n: i for i, n in enumerate(nm)}; regs = sorted(D["regs"]); assert regs == list(range(len(regs))); F = GP * D["N"]; pos = {int(v): i for i, v in enumerate(PH)}; ev = []
    for i, (a, ka, b, kb, m) in enumerate(D["kill"]):
        if i != drop:
            ev += [(int(L[b][1]) + GP * int(PH[p]) + P * kb, 0, ix[a], ix[b], p, m // D["N"]) for p in range(K)]
    for r in regs:
        t = int(L[f"T.{r}"][1]); ev += [(t + GP * int(PH[p]) + P * 3, 1, ix[f"T.{r}"], r, p, 0) for p in range(K)] + [(t + GP * (OPW + CLEAR + 30), 2, 0, r, 0, 0)]
    E = np.array([(int(t // F), int(t % F), *r) for t, *r in ev], np.int64); E = E[np.lexsort((E[:, 2] != 2, E[:, 1]))]; lo, hi = int(E[:, 0].min()), int(E[:, 0].max()); assert hi - lo + 4 + E[:, 6].max() < W
    pat = np.ones((2, len(INS), K), bool)
    for o, s in enumerate("+-"):
        for j, n in enumerate(INS):
            pat[o, j, [pos[x + OPW] for x in D["pat"][s][n]]] = False
    al = np.ones((len(nm), W, K), bool); al[ix["START"]] = False
    for n in nm:                                                            # 型の輪は、前からずっと型を持っている
        if n[0] == "R" and n[1] != "'":
            al[ix[n], -3 % W] = np.isin(PH, np.array(D["pat"][n[-1]][n[1:-1]]) + OPW)
    if lo < -1:
        al[ix["START"], 0] = True                                           # コマ 0 が、計算を始める前に用意される場合
    cnt = np.array(start, np.int64); ops = np.zeros(nops + 100, np.int64); ins = np.array([[ix[f"{n}.{r}"] for n in INS] for r in regs]); hit = np.full((len(regs), W), -99)
    bad, g, no = go(E, al, cnt, ins, pat, ix["START"], -lo, lo - 2, frames, ops, hit); return bad, cnt.tolist(), no, ops[:no].tolist()


def run(D, start, drop=None):
    c, n, k, kinds, ops = table(D["prog"], start); bad, e, no, o = circuit(D, start, k + 60, len(ops), drop)
    return dict(R1=start[1], R2=start[2], start=list(start), instructions=n, frames=k, generations=k * D["N"] * GP, circuit=e, table=c, same_registers=not bad and e == c, operations=len(ops), same_operations=not bad and o == ops, kinds=kinds)


if __name__ == "__main__":
    D = settle(read_layout("runs/logic_3-6-5_u22_layout.json.gz")); t = time.time(); r = run(D, [int(x) for x in sys.argv[1].split(",")]); print(r, round(time.time() - t), "秒")
    if "--save" in sys.argv:
        p = "runs/logic_3-6-5_u22_logic_runs.json"; J = json.load(open(p, encoding="utf8")); J["results"] = [x for x in J["results"] if x["start"] != r["start"]] + [r]; json.dump(J, open(p, "w", encoding="utf8"), ensure_ascii=False, indent=1)
