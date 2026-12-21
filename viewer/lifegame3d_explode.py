"""3次元ライフゲーム：2次元と同じルール（B3/S23）をそのまま使う → 増えすぎる

隣が8個から26個に増えるので「3で誕生、2〜3で生存」では誕生が起きやすすぎ、
中央の小さな種が爆発的に広がって、ぐちゃぐちゃの塊になる。
"""
import numpy as np

import view3d

N = view3d.N


def seed():
    # 中央の 12×12×12 に、30% の密度でランダムに置く
    cells = np.zeros((N, N, N), np.int8)
    a = (N - 12) // 2
    cells[a:a + 12, a:a + 12, a:a + 12] = np.random.random((12, 12, 12)) < 0.3
    return cells


view3d.run("3D  B3/S23（2Dと同じ）", birth=[3], survive=[2, 3], make_seed=seed)
