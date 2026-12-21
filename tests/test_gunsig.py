"""gunsig（銃の動く部分の目印・ルールの範囲）の CPU 側のテスト。

銃そのものでの確かめ（3,6/5 の周期 288 の銃 4 つが同じ目印になること）は時間がかかるので、
自動テストには入れていない（RESEARCH_LOG 26 節）。
"""
import random

import gunsig as G
import satparts as P


def test_clusters_same_as_satparts():
    rng = random.Random(1)
    for d in (1, 2, 3, 5):
        cells = {(rng.randrange(14), rng.randrange(14), rng.randrange(14)) for _ in range(80)}
        a = sorted(sorted(g) for g in P.clusters(cells, d))
        b = sorted(sorted(g) for g in G.clusters(cells, d))
        assert a == b


def test_clusters_empty():
    assert G.clusters([], 2) == []


def test_ranges():
    assert G.ranges([1, 2, 3, 5, 7, 8]) == "1-3,5,7-8"
    assert G.ranges([]) == ""


def test_ckey_ignores_orientation_and_position():
    shape = [(0, 0, 0), (1, 0, 0), (1, 1, 0), (1, 1, 2)]
    moved = [(10 - y, 5 + x, 7 - z) for x, y, z in shape]       # 回して、裏返して、動かしたもの
    assert G.ckey(shape) == G.ckey(moved)
