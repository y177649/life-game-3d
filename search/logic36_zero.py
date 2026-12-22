"""3,6/5：本物の銃 11 台の ±1（logic36_module3.py）に、0 の判定をつなぐ。
1 コマ（N 枠）の前半で ±1 をし、後半の TS 枠目から 6 隻を横から静物の 0 の位置に当てる。数 0 なら 6 隻とも食べられ、1 以上なら 6 隻とも素通りする。
判定の宇宙船・信号線・門の宇宙船は、決まった枠に直接置く。
usage: python -X utf8 logic36_zero.py DIR 置き方の番号 判定の番号 はじめの数 操作,操作,…    （操作は 1、-1、0）"""
import json
import os
import sys
import time

import numpy as np

import logic36_module2 as M2
import logic36_module3 as M
from logic36_circuit import SH, V
from logic36_design import probe

N, GAP, TS, NT = 160, 144, 110, 6


def tests():
    """0 の判定の当て方 (向き, 静物の最小の角から見た位置)。ship は時刻 t に SH[向き].at(t) + 位置"""
    return [(tuple(r["dir"]), probe(tuple(r["dir"]), *g)) for r in json.load(open("runs/logic_3-6-5_zero.json")) if r["module"] == 0 for g in r["good"]]


def simulate(o, rec, it, n0, ops):
    """戻り値：コマごとの (数, 通り抜けた判定の宇宙船の数, 数・まわりが正しいか)"""
    D, lib = M.setup(o); L = M.load(D, lib, json.load(open("runs/logic_3-6-5_module3.json"))[rec]); low = min(L.k.values()); G = M.far_gates(L, np.random.default_rng(0), (low - 4, low - 7))
    K, S, T0, _ = M.real(L, ops, N, GAP, -75, {h: 12 for h in L.X}, G); B = np.array(D[0]["block"], np.int64); d, q = tests()[it]; q = q + B.min(0); i = [abs(x) for x in d].index(1)
    q = q - 120 * V(*d); go = lambda f, s: 48 * (N * f + TS + s)              # 盤面に入れるのは、線から約 165 マス手前
    S += [(d, go(f, s), q, go(f, s)) for f in range(len(ops)) for s in range(NT)]; S.sort(key=lambda x: x[3]); e = np.concatenate(K + [B + [0, 0, 15 * n0]]); T, n, out, first = T0, n0, [], True
    for f, op in enumerate(ops):
        n += op; seen = 0; clean = True
        for s in range(NT):
            t = go(f, s) + 380                                              # 線を約 120 マス過ぎた所にいるはずの時刻
            e = M2.play([e], [x for x in S if x[3] > T or first], t - T, T, cap=150000, zb=15 * (low - 34) - 60, out=320); T = t; first = False
            if e is None:
                return out + ["増えすぎ"]
            g = set(map(tuple, e.tolist())); seen += set(map(tuple, (SH[d].at(380) + q).tolist())) <= g
        w = e[(np.abs(e[:, :2] - [0, 5]).max(1) < 45) & (e[:, 2] > -300)]; clean = M2.same(w, B + [0, 0, 15 * n])
        out.append((n, seen, clean)); print("判定", it, "向き", d, "コマ", f, "操作", op, "数", n, "通り抜け", seen, "まわりが正しい", clean, "合格" if clean and seen == (0 if n == 0 else NT) else "★不合格", flush=True)
    return out


if __name__ == "__main__":
    o, rec, it, n0 = sys.argv[1], *map(int, sys.argv[2:5]); t = time.time(); simulate(o, rec, it, n0, tuple(int(x) for x in sys.argv[5].split(","))); print("終わり", round(time.time() - t), "秒", flush=True)
