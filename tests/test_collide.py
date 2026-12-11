"""objlib（探索で出た種から部品の一覧を作る）と collide_gpu（振動子どうしの総当たり）の CPU 側のテスト。

GPU の部分（place カーネル）は自動テストに入れていない。変えたら手元で CPU と照合する
（2026-12-12：4,5/5 と 5,7/6 で各 600 個、初期状態・決着の分類・周期の不一致 0）。
"""
import json

import numpy as np

import collide_gpu as CG
import gunverify as V
import objlib as O
import satparts as P

# 4,5/5 の静物：2×2×2 の立方体から 2 セル抜いたもの（生きたセルはどれも隣が 5、空いた 2 セルは隣が 6）
STILL_4555 = [(0, 0, 0), (0, 0, 1), (0, 1, 0), (0, 1, 1), (1, 0, 0), (1, 1, 1)]


def test_still_life():
    S, B = P.parse("4,5/5")
    assert P.life(set(STILL_4555), S, B) == set(STILL_4555)
    assert O.period_free(STILL_4555, S, B, 8) == 1


def test_canon_ignores_orientation_and_position():
    k = O.canon([frozenset(STILL_4555)])
    for s in O.SYMS:
        moved = [(c[0] + 5, c[1] - 3, c[2] + 7) for c in O.orient(STILL_4555, s)]
        assert O.canon([frozenset(moved)]) == k


def test_objects_from_soup_splits_components():
    a = [(c[0] + 8, c[1] + 8, c[2] + 8) for c in STILL_4555]
    b = [(c[0] + 20, c[1] + 12, c[2] + 16) for c in O.orient(STILL_4555, O.SYMS[5])]
    objs = O.objects_from_soup(a + b, "4,5/5")
    assert len(objs) == 2 and all(q == 1 for q, _, _ in objs)


def test_near_offsets_single_cells():
    a = np.array([[0, 0, 0]])
    d = CG.near_offsets(a, a, 2)
    assert len(d) == 5 ** 3 - 1                     # 重ならず、距離 2 以下
    assert np.abs(d).max() == 2 and not (d == 0).all(1).any()


def test_library_seeds(tmp_path):
    path = tmp_path / "lib.json"
    json.dump({"4,5/5": [{"period": 1, "cells": [list(c) for c in STILL_4555], "pop_min": 6, "pop_max": 6,
                          "box": [2, 2, 2], "count": 1}]}, open(path, "w", encoding="utf-8"))
    lib = CG.Library(str(path), "4,5/5", minp=1)
    assert len(lib.objs) == 1 and 1 < len(lib.var[0]) <= 48
    n = 0
    for desc, info in lib.seeds(0, 0, 2, (32, 32, 32)):
        for row in desc[::7]:
            cells = CG.host_cells(lib, row)
            assert len(cells) == 12                          # 2 つの部品は重ならない
            arr = np.array(sorted(cells))
            assert arr.min() >= 3 and arr.max() <= 28        # 壁から 3 以上離す
            # 候補の確認（gunverify.place）で置き直しても同じ場所になる
            assert set(map(tuple, np.argwhere(V.place(sorted(cells), (32, 32, 32))).tolist())) == cells
        n += len(desc)
    assert n == lib.count(2, (32, 32, 32))[0] > 0


def test_clusters_and_reflector_output():
    g = P.Glider("4,5/5")
    a = g.at(0, (0, 0, 0))
    b = {(-c[0] + 20, c[1], c[2]) for c in a}
    assert len(P.clusters(a | b)) == 2
    # 遠くの静物の横をグライダーが通り過ぎる：触媒は戻り、出ていくのは同じ向きのグライダー1つ
    far = [(c[0] + 30, c[1] + 30, c[2]) for c in STILL_4555]
    r = P.check_reflector(g, far, sorted(g.at(0, (0, 0, 0))))
    assert r["ok"] and r["n"] == 1 and r["objects"][0]["same_dir"]


def test_splitter_needs_symmetry():
    g = P.Glider("4,5/5")
    assert P.reflector(g, 4, 24, 0, (-1, 1, 0), False, 1, 1) == (None, "BAD_DIR")
