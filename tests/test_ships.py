"""見つけた宇宙船のデータと、宇宙船探索の共通関数のテスト（GPU は使わない）"""
import json
import os

import numpy as np
import pytest

import gsearch2 as g
import ship_info

SHIPS = json.load(open(os.path.join(os.path.dirname(__file__), "..", "search", "ships", "ships.json"), encoding="utf-8"))

BAYS_4555_GLIDER = [[0, 0, 0], [0, 0, 1], [1, 0, 2], [1, 1, 0], [1, 1, 1],
                    [2, 0, 2], [2, 1, 0], [2, 1, 1], [3, 0, 0], [3, 0, 1]]


def test_parse_rule():
    t = g.parse("5,7/6")
    assert {i // 2 for i in np.flatnonzero(t) if i % 2 == 0} == {6}
    assert {i // 2 for i in np.flatnonzero(t) if i % 2 == 1} == {5, 7}


def test_bays_4555_glider():
    p, d = g.test_glider(np.array(BAYS_4555_GLIDER), g.parse("4,5/5"))
    assert p == 4 and sorted(map(abs, d)) == [0, 1, 1]


@pytest.mark.parametrize("ship", SHIPS, ids=[s["id"] for s in SHIPS])
def test_ship_moves_as_recorded(ship):
    p, d = g.test_glider(np.array(ship["cells"]), g.parse(ship["rule"]))
    assert p == ship["period"] and list(d) == ship["disp"]


@pytest.mark.parametrize("ship", SHIPS, ids=[s["id"] for s in SHIPS])
def test_rle3_round_trip(ship):
    text = ship_info.rle3(ship["cells"], ship["rule"])
    a = np.array(ship["cells"]); a = a - a.min(0)
    assert ship_info.parse_rle3(text) == set(map(tuple, a.tolist()))
    assert f"rule=3D{ship['rule']}" in text.splitlines()[1]


def test_rle3_matches_files():
    folder = os.path.join(os.path.dirname(__file__), "..", "search", "ships")
    for ship in SHIPS:
        with open(os.path.join(folder, ship["id"] + ".rle3"), encoding="utf-8") as f:
            assert f.read() == ship_info.rle3(ship["cells"], ship["rule"])


def test_glide_reflection_of_s1():
    s1 = next(s for s in SHIPS if s["id"].startswith("S1"))
    info = ship_info.info(s1)
    assert info["glide"] == (7, "mirror ⊥y")
    assert info["rule_min"] == "S5,7/B6"
