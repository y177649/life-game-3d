"""3,6/5：+1・−1 の当て方（runs/logic_3-6-5_plusminus.json）を、無作為な順に続けて使い、別に書いた計算（satparts.evolve）とも比べる。
usage: python -X utf8 logic36_pm_check.py"""
import json
import os

import numpy as np

from logic36 import Z, key, unkey
from logic36_circuit import SH
from logic36_machine import fast
from satparts import evolve

D = json.load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "runs", "logic_3-6-5_plusminus.json"))); B = np.array(D["block"], np.int64); DX = np.array(D["lane2"] + [0])
same = lambda a, b: len(a) == len(b) and set(map(tuple, np.asarray(a).tolist())) == set(map(tuple, np.asarray(b).tolist()))


def board(ops, h=0, gap=144, far=4):
    """ops の順に当てる宇宙船。静物は高さ h（15 マスで 1）から始まる"""
    c = [B + [0, 0, 15 * h]]; i = 0
    for o in ops:
        for l, cl in D[o]:
            c.append(SH[Z].at(-gap * i) + l * DX + [0, 0, cl - 15 * far]); i += 1
    return np.concatenate(c), i


rng = np.random.default_rng(1); bad = 0; n = 0
for trial in range(12):
    ops = ["+" if rng.random() < .5 else "-" for _ in range(6)]; h = int(rng.integers(8, 14)); c, i = board(ops, h); e = unkey(fast(key(c), 144 * i + 900)); g = h + sum(1 if o == "+" else -1 for o in ops); ok = same(e, B + [0, 0, 15 * g]); n += 1; bad += not ok
    print("はじめの高さ", h, "".join(ops), "→", g, "正しい" if ok else "違う", flush=True)
print("無作為な 6 回続き", n, "通り、違い", bad)
for o in "+-":
    for h in (0, 7, 40):
        c, i = board([o], h); e = unkey(fast(key(c), 144 * i + 60 * h // 3 * 1 + 700 + 20 * h)); print(o, "高さ", h, "正しい" if same(e, B + [0, 0, 15 * (h + (1 if o == "+" else -1))]) else "違う")
    c, i = board([o]); T = 144 * i + 240; e = evolve(set(map(tuple, c.tolist())), {3, 6}, {5}, T); print(o, "別の計算", "正しい" if same(sorted(e), B + [0, 0, 15 if o == "+" else -15]) else "違う", "宇宙船", i, "隻")
for gap in (48, 96, 144, 192, 240):
    print("間隔", gap, "世代", {o: same(unkey(fast(key(board([o], 0, gap)[0]), gap * len(D[o]) + 300)), B + [0, 0, 15 if o == "+" else -15]) for o in "+-"})
