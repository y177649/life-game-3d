"""satparts（SAT でグライダー銃の部品を探す）のテスト。

SAT ソルバー（OR-Tools）が要るテストは、OR-Tools が入っていなければ飛ばす（GitHub の自動テストには入れていない）。
"""
import random

import pytest

import satparts as P

# 2026-12-12 に SAT（eater モード）で見つけた 4,5/5 のグライダーを食べる 10 セルの静物と、そこへ向かうグライダー
EATER_4555 = [(2, 8, 8), (2, 8, 9), (2, 9, 8), (2, 9, 9), (3, 9, 9), (4, 9, 9), (5, 8, 8), (5, 8, 9), (5, 9, 8), (5, 9, 9)]
GLIDER_4555 = [(2, 4, 4), (2, 4, 5), (3, 4, 6), (3, 5, 4), (3, 5, 5), (4, 4, 6), (4, 5, 4), (4, 5, 5), (5, 4, 4), (5, 4, 5)]


@pytest.mark.parametrize("rule", ["4,5/5", "5,7/6"])
def test_glider_is_canonical(rule):
    g = P.Glider(rule)
    assert g.p == 4 and g.d == (0, 1, 1) and g.sym
    assert all(len(f) == 10 for f in g.frames)
    # 4 世代でちょうど d だけ進む
    assert P.evolve(g.cells, g.S, g.B, 4) == {(c[0], c[1] + 1, c[2] + 1) for c in g.cells}


def test_min_stream_period():
    assert P.min_stream_period(P.Glider("4,5/5")) == 11
    assert P.min_stream_period(P.Glider("5,7/6")) == 14


def test_known_eater():
    g = P.Glider("4,5/5")
    assert P.life(set(EATER_4555), g.S, g.B) == set(EATER_4555)    # 静物
    assert P.check_eater(g, EATER_4555, GLIDER_4555)                 # グライダーを食べて元に戻る
    assert not P.check_eater(g, EATER_4555[:-1], GLIDER_4555)        # 1 セル欠けると静物でない


def test_eater_is_not_reflector():
    g = P.Glider("4,5/5")
    r = P.check_reflector(g, EATER_4555, GLIDER_4555)
    assert not r["ok"] and "eater" in r["why"]


def test_free_glider_is_not_eaten():
    g = P.Glider("4,5/5")
    far = [(x + 20, y, z) for x, y, z in EATER_4555]   # 触媒を遠くへ置くとグライダーは通り過ぎる
    assert not P.check_eater(g, far, GLIDER_4555)


def test_model_step_matches_evolution():
    """箱の外を本当の値に固定し、最初の状態を与えると、SAT の解は本当の時間発展と一致し、外を1セル変えると解がない"""
    pytest.importorskip("ortools")
    g = P.Glider("4,5/5")
    random.seed(3)
    pat = {(random.randrange(2, 7), random.randrange(2, 7), random.randrange(2, 7)) for _ in range(40)}
    H = [pat]
    for _ in range(2):
        H.append(P.life(H[-1], g.S, g.B))
    for enc in ("hier", "cnf", "flat"):
        M = P.Model(g.S, g.B, (5, 5, 5), False)
        M.enc, M.hier = enc, enc != "flat"
        sh = [{(c[0] - 2, c[1] - 2, c[2] - 2) for c in h} for h in H]
        layers = [M.layer() for _ in range(3)]
        outside = lambda st: {c for c in st if not M.inB(c)}
        assert all(M.step(layers[t], layers[t + 1], outside(sh[t]), outside(sh[t + 1]), M.cells() + M.ring()) for t in range(2))
        for c in M.cells():
            M.m.Add(layers[0][c] == (1 if c in sh[0] else 0))
        s, st = P.solve(M, 60, 2)
        assert st in ("OPTIMAL", "FEASIBLE"), enc
        assert all(s.Value(layers[t][c]) == (1 if c in sh[t] else 0) for t in range(3) for c in M.cells()), enc
