"""3,6/5 の端のない計算：表が小さくても止まらず、別の計算（密な配列）と同じ答えになるか"""
import numpy as np
import pytest
from scipy.ndimage import convolve

from logic36 import key, unkey
from logic36_machine import NB27, _run
from logic36_module import run


def soup(n, seed=1):
    g = np.random.default_rng(seed).random((n, n, n)) < 0.25
    return np.argwhere(g).astype(np.int64)


def dense(cells, n, pad):
    size = cells.max() + 1 + 2 * pad; g = np.zeros((size,) * 3, np.int64); g[tuple((cells + pad).T)] = 1
    K = np.ones((3, 3, 3), np.int64); K[1, 1, 1] = 0
    for _ in range(n):
        s = convolve(g, K, mode="constant"); g = np.where(g == 1, (s == 3) | (s == 6), s == 5).astype(np.int64)
    return np.argwhere(g) - pad


def as_set(c):
    return set(map(tuple, np.asarray(c).tolist()))


def test_small_table_grows_and_matches_dense():
    c = soup(14)
    want = as_set(dense(c, 12, 14)); assert want
    for bits in (6, 10, 19):                       # 6 と 10 では、直す前は終わらない
        assert as_set(unkey(_run(key(c), 12, NB27, (1 << bits) - 1))) == want


def test_run_large_board():
    c = soup(50)                                   # 約 3 万セル（前の上限 12000 と、2^19 の表に入る数より多い）
    assert len(c) > 25000
    assert as_set(run(c, 4, 10**6)) == as_set(dense(c, 4, 6))


def test_step_raises_when_table_is_full():
    import logic36_r110_run as U
    with pytest.raises(MemoryError):
        U.Sim(soup(14), bits=8).run(1)


def test_react_sim_gives_up_when_table_is_full():
    from logic36_react import sim
    c = np.argwhere(np.ones((13, 13, 13), bool)).astype(np.int64) * 3      # 触るマスが重ならない 2197 セル（× 27 は 32767 より多い）
    assert len(sim(np.sort(key(c)), 1, NB27, 3000)) == 0
