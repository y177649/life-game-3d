"""グライダー銃の判定のテスト（2次元のゴスパー銃で確かめる）"""
import re

import gunverify as V

GOSPER = "24bo$22bobo$12b2o6b2o12b2o$11bo3bo4b2o12b2o$2o8bo5bo3b2o$2o8bo3bob2o4bobo$10bo5bo7bo$11bo3bo$12b2o!"


def rle2d(s):
    cells, x, y = [], 0, 0
    for n, ch in re.findall(r"(\d*)([bo$!])", s):
        n = int(n or 1)
        if ch == "o":
            cells += [(x + i, y) for i in range(n)]; x += n
        elif ch == "b":
            x += n
        elif ch == "$":
            y += n; x = 0
    return cells


def test_gosper_gun_is_a_gun():
    r = V.verify(rle2d(GOSPER), "B3/S23", (80, 80), T=600, pmax=64, window=64)
    assert r is not None and r["period"] % 30 == 0 and r["kill_per_period"] > 0


def test_glider_is_not_a_gun():
    assert V.verify([(1, 0), (2, 1), (0, 2), (1, 2), (2, 2)], "B3/S23", (40, 40), T=300, pmax=64, window=64) is None


def test_oscillator_is_not_a_gun():
    assert V.verify([(0, 0), (1, 0), (2, 0)], "B3/S23", (40, 40), T=300, pmax=64, window=64) is None


def test_3d_glider_is_not_a_gun():
    from test_ships import BAYS_4555_GLIDER
    assert V.verify(BAYS_4555_GLIDER, "4,5/5", (24, 24, 24), T=200, pmax=32, window=32) is None


def test_step_matches_rule_in_3d():
    import numpy as np
    import gsearch2 as g
    from test_ships import BAYS_4555_GLIDER
    c = V.place(BAYS_4555_GLIDER, (16, 16, 16))
    for _ in range(4):
        c, _ = V.step(c, V.rule_table("4,5/5"))
    assert c.sum() == 10
    p, _ = g.test_glider(np.argwhere(c), g.parse("4,5/5"))
    assert p == 4
