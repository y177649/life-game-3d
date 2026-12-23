"""±1 の部品のずらす列：一覧の衝突が決めた時間内にきれいに終わるか、すれ違いの判定が正しいか"""
import json
import os

import numpy as np
import pytest

import logic36_module3 as M
from logic36 import Z, key, unkey
from logic36_circuit import SH, V
from logic36_machine import fast

RUNS = os.path.join(os.path.dirname(M.__file__), "runs")
LIB = json.load(open(os.path.join(RUNS, "logic_3-6-5_shiftlib.json")))


def as_set(c):
    return set(map(tuple, np.asarray(c).tolist()))


@pytest.mark.parametrize("shift", sorted(LIB))
def test_shift_is_clean_in_time(shift):
    """直角の衝突のあと CLEAN 世代で、ずれた宇宙船（+4 は逆向きの 1 隻も）だけが残る"""
    for d, dt, x, y, z, w, u in LIB[shift]:
        d = tuple(d); T0, T1 = -120, int(z / .75 + M.CLEAN[int(shift)])
        e = unkey(fast(key(np.concatenate([SH[Z].at(T0), SH[d].at(T0 - dt) + V(x, y, z)])), T1 - T0))
        want = as_set(SH[Z].at(T1 - w[0]) + V(*w[1:]))
        if u:
            want |= as_set(SH[(0, 0, -1)].at(T1 - u[0]) + V(*u[1:]))
        assert as_set(e) == want


def test_passes():
    assert M.passes(0, V(0, 0, 0), M.X, 0, V(0, 60, 0))                     # 遠ければ無傷
    d, dt, x, y, z, _, _ = next(b for b in LIB["9"] if tuple(b[0]) == M.X)
    assert not M.passes(0, V(0, 0, 0), M.X, dt, V(x, y, z))                 # ずらす衝突は無傷ではない
