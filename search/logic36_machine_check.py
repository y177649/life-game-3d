"""logic36_machine の結果を、別に書いた計算（numpy の unique で数える）で確かめる。外へ出たものを消す所だけ共通。
usage: python -X utf8 logic36_machine_check.py DIR n"""
import os
import sys

import numpy as np

from logic36 import key, unkey
from logic36_machine import crop, count, fast, pickle, start

B = 1 << 14
NEAR = np.array([(x * B + y) * B + z for x in (-1, 0, 1) for y in (-1, 0, 1) for z in (-1, 0, 1)], np.int64)


def step(c):
    p = c + B // 2; k = np.sort((p[:, 0] * B + p[:, 1]) * B + p[:, 2]); u, n = np.unique((k[:, None] + NEAR).ravel(), return_counts=True)
    a = np.zeros(len(u), bool); a[np.searchsorted(u, k)] = True; n = n - a; u = u[np.where(a, (n == 3) | (n == 6), n == 5)]
    return np.stack([u // B // B, u // B % B, u % B], 1) - B // 2


o, n = sys.argv[1], int(sys.argv[2]); D = pickle.load(open(os.path.join(o, "machine.pkl"), "rb")); c, _ = start(D, n); d = np.sort(key(c)); lo, hi = c.min(0) - 30, c.max(0) + 30; hi[2] = max(hi[2], 15 * n + 60)
for t in range(48, D["N"] * 48 * (n + 1) + 49, 48):
    for _ in range(48):
        c = step(c)
    d = fast(d, 48)
    if t % 96 == 0:
        c = crop(c, lo, hi); d = np.sort(key(crop(unkey(d), lo, hi)))
    if not np.array_equal(np.sort(key(c)), np.sort(d)):
        print("食い違い", t); sys.exit(1)
    if t % 3456 == 0:
        print(t, "世代まで一致。数", count(c, D["obj"]), flush=True)
print("OK")
