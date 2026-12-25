"""証明（docs/PROOF_TURING.md）の検査のうち、速く終わるもの。全部は search/logic36_verify.py"""
import os

import numpy as np
import pytest

import logic36_verify as VF
from logic36_cluster import Board
from logic36_module import run


@pytest.fixture(autouse=True)
def in_search(monkeypatch):
    monkeypatch.chdir(os.path.dirname(VF.__file__))


@pytest.mark.parametrize("name", ["move_layout", "addmachine_layout"])
def test_layout_passes(name):
    assert VF.layouts(names=[name]) == {name: []}


def test_broken_layouts_are_found():
    r = VF.broken(); assert len(r) == 19 and all(r.values()), r


@pytest.mark.parametrize("start,ops", [([1, 1], ["-0", "+1"]), ([2, 0], ["-0", "+1", "-0", "+1"])])
def test_move_machine_logic(start, ops):
    """一般の配線プログラムが作った move の、論理の計算"""
    from logic36_logic import read_layout, simulate
    end, log = simulate(read_layout(VF.LAYOUTS["move_layout"]), start, 3 * len(ops)); assert end == [0, sum(start)] and [x[2] + str(x[1]) for x in log if x[2]] == ops


def test_halt_wait():
    """答えを読むまでに待つ時間（halt_wait）。保存してある配置では 0。カウンター 1 だけを 4 コマ遅らせると、その分だけ長くなる"""
    from logic36_logic import halt_wait, read_layout
    for n in ("move_layout", "double_layout", "u22_layout"):
        assert halt_wait(read_layout(VF.LAYOUTS[n])) == 0
    D = read_layout(VF.LAYOUTS["move_layout"]); F = 48 * D["N"]; Q, t = D["base"][1]; D["base"][1] = (Q, t + 4 * F); assert 2.5 * F < halt_wait(D) < 3.5 * F


@pytest.mark.parametrize("start,end", [([1, 0], [0, 0]), ([3, 0], [2, 0]), ([0, 0], [0, 1])])
def test_halt_after_last_operation(start, end):
    """止まる命令自身の ±1 が、合図のあとに来る機械 dechalt：待ち時間が 0 でなく、論理の計算の答えが正しい"""
    from logic36_logic import halt_wait, read_layout, simulate
    D = read_layout(VF.LAYOUTS["dechalt_layout"]); assert halt_wait(D) == 211936 and simulate(D, start, 6)[0] == end


@pytest.mark.parametrize("seed", range(4))
def test_cluster_board_equals_direct(seed):
    """塊ごとの計算（logic36_cluster）が、普通の計算と全セルで一致する。塊が近づいたり離れたりするように、宇宙船と乱数の塊を散らす"""
    from logic36_circuit import DD, SH
    rng = np.random.default_rng(seed); c = [rng.integers(0, 7, (110, 3)) + rng.integers(-60, 60, 3) for _ in range(12)] + [SH[DD[rng.integers(6)]].at(int(rng.integers(20))) + rng.integers(-60, 60, 3) for _ in range(40)]
    e = np.unique(np.concatenate(c), axis=0); b = Board(); b.add(e); f = lambda x: set(map(tuple, np.asarray(x).tolist()))
    for _ in range(10):
        for _ in range(20 // b.n):
            b.step()
        e = run(e, 20, 10**6); assert f(b.cells()) == f(e)
    assert len(e) > 50


def test_delta_equals_cluster():
    """48 世代前と違う所だけの計算（logic36_delta）が、取り除きも含めて、前の版（logic36_cluster）と全セルで一致する"""
    from logic36_delta_check import random_boards
    assert random_boards(1, 0, 12) == 360


def test_run_far():
    """座標が大きい所（±2^20 の前後と、その先）でも、同じ形になる"""
    c = np.argwhere(np.random.default_rng(1).random((9, 9, 9)) < .25); want = set(map(tuple, run(c, 6, 10**6).tolist())); assert want
    for o in ([1 << 20, 0, -5], [-(1 << 20), 3, 1 << 20], [-1321730, 2740726, 7], [(1 << 20) - 9] * 3):
        assert set(map(tuple, (run(c + np.array(o), 6, 10**6) - np.array(o)).tolist())) == want


def test_events_equals_cluster():
    """出来事の順の計算（logic36_events）が、無作為な盤面で、前の版（logic36_cluster）と毎歩、全セルで一致する"""
    from logic36_events_check import random_boards
    assert random_boards(5, 0, 12, 40) > 300


def test_independent_program():
    """numpy だけで書いた別の計算：公開している形が合格し、乱数の盤面でいつもの計算と一致する"""
    import logic36_independent as I
    assert all(I.parts().values())
    for seed in range(3):
        c = np.argwhere(np.random.default_rng(seed).random((26, 26, 26)) < .25) - 13; assert I.same(I.run(c, 9), run(c, 9, 10**6))


def test_simulate_order():
    """カウンターの番号・型の枠の並び順を変えても、番号がとんでいても、論理の計算は同じ（ファズ試験で見つかった不具合。RESEARCH_LOG 75 節）"""
    from logic36_logic import read_layout, simulate; D = read_layout(VF.LAYOUTS["move_layout"]); want = simulate(D, [2, 1], 9)[0]; E = dict(D, regs=D["regs"][::-1], pat={o: {n: list(v)[::-1] for n, v in p.items()} for o, p in D["pat"].items()}); assert want == simulate(E, [2, 1], 9)[0] == [0, 3]


def test_logic_uses_64_bit_times():
    """2^31 世代を超えても、枠と時刻の桁があふれない（Windows の NumPy 1 の既定の整数は 32 ビット。U22 の 582 コマ目であふれた）"""
    import numpy as np
    from logic36_logic import phases, read_layout, simulate
    D = read_layout(VF.LAYOUTS["move_layout"]); _, S, _ = simulate(D, [1, 0], 3, 0); assert phases(D).dtype == np.int64 == S.dtype


def test_u22_program_code():
    """番号の読み方（logic36_u22_code.py）が、命令表をそのまま実行した答え・命令の数と同じ。番号 323 は 2 命令のプログラムで、答えは 1"""
    import numpy as np
    from logic36_compile import MACHINES
    from logic36_logic import reference
    from logic36_u22_code import code, show, table, prog
    T = prog(); halted = 0
    for x in range(0, 700):
        for y in (0, 3):
            n, c, _ = code(x, y, 100); a, b = table(T, np.array([0, x, y, 0, 0, 0, 0, 0]), n if n > 0 else 20000); assert (a == n and (b == c).all()) if n > 0 else a < 0; halted += n > 0
    assert halted > 200 and [v[0] for v in show(323, 8)] == [5, 7]
    c, tr, j = reference(MACHINES["u22"], [0, 323, 0, 0, 0, 0, 0, 0], 10 ** 5); assert j == "H" and len(tr) == 31023 and c == [1, 323, 1, 1, 0, 0, 5, 0] == code(323, 0, 100)[1].tolist()


def test_start_when_gun_is_close_to_collision(monkeypatch):
    """銃が最初の衝突のすぐ手前にある配置（無作為に作った機械で見つかった）でも、撃ったばかりの宇宙船を二重に数えずに、はじめの形を作れる。
    直す前は「重なり」で止まった。logic36_whole.start の形とも全セルで一致する（2 分半かかるので、ここではしない。RESEARCH_LOG 105 節）"""
    import functools
    import logic36_events_run as ER
    import logic36_layout_proof as LP
    import logic36_r110 as R
    from logic36_logic import read_layout
    [monkeypatch.setattr(LP, f, functools.lru_cache(None)(getattr(LP, f))) for f in ("module", "splash")]
    R.init("runs/logic36_parts"); old, hit = ER.fresh, []
    def spy(c, l, s0, T0, taken):
        y = old(c, l, s0, T0, taken); hit.append((taken, len(c) - len(y))); return y
    monkeypatch.setattr(ER, "fresh", spy); b, rows, T0, cells = ER.start_rows("runs/logic36_parts", read_layout("runs/logic_3-6-5_near_gun_layout.json.gz"), [3, 2], log=lambda *a, **k: None)
    x = np.concatenate([b.shape[i] + np.array(p) for i, *p in rows.tolist()]); assert len(np.unique(x, axis=0)) == len(x) == cells
    assert sum(t for t, _ in hit) == 1 and all((k > 0) == t for t, k in hit)


def test_naive_blocks_equal_array_sum():
    """途中の盤面の全体の比較に使う素朴な計算（区画に分け、表を使い回す）が、配列をずらして足すだけの計算で 48 世代進めた結果と同じか。区画の境（座標 0）をまたぐ無作為な盤面で比べる"""
    import logic36_events_cells as C
    import logic36_u22_cells as U
    for seed in range(3):
        rng = np.random.default_rng(seed)
        parts = [np.argwhere(rng.random((12, 12, 12)) < 0.2) for _ in range(5)]
        rows = np.array([[i, *rng.integers(-20, 9, 3)] for i in range(5)])
        P = np.unique(np.concatenate([p + r[1:] for p, r in zip(parts, rows)]), axis=0)
        rows, cells = np.c_[np.arange(len(P)), P], np.zeros((len(P), 3), np.int64)
        st, cnt = np.arange(len(P)), np.ones(len(P), np.int64)
        g = np.zeros((144,) * 3, np.int8)
        g[tuple((P + 72).T)] = 1
        for _ in range(48):
            n = g
            for a in range(3):
                n = n + np.roll(n, 1, a) + np.roll(n, -1, a)
            g = (((g == 1) & ((n == 4) | (n == 7))) | ((g == 0) & (n == 5))).astype(np.int8)
        Q = np.argwhere(g) - 72
        assert abs(Q).max() < 71
        assert len(Q)
        bx, bs, be, br = U.split(rows, np.ones((len(P), 3), np.int64))
        assert len(bx) == 8
        got = C.blocks(rows, st, cnt, cells, bs, be, br, bx, 0, len(bx))
        want = U.total(np.c_[np.arange(len(Q)), Q], np.arange(len(Q)), np.ones(len(Q), np.int64), np.zeros((len(Q), 3), np.int64))
        assert got[:3] == want
        rows[0, 1] += 1                                                     # 1 マスだけずらすと、違いがわかるか
        assert C.blocks(rows, st, cnt, cells, bs, be, br, bx, 0, len(bx))[:3] != want
