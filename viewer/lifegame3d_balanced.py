"""3次元ライフゲーム：3次元用に調整したルール（Bays 4555 = B5/S45）→ ちょうどいい

Carter Bays (1987) が「増えすぎない」「グライダーが存在する」を条件に選んだルール。
全体にランダムに種をまくと、いったん大きく増えて混沌とした後、
数十世代かけて数を減らし、止まった形や点滅する形が少しだけ残る。
"""
import numpy as np

import view3d

N = view3d.N


def seed():
    # 盤面全体に、20% の密度でランダムに置く
    return (np.random.random((N, N, N)) < 0.2).astype(np.int8)


view3d.run("3D  B5/S45（Bays 4555）", birth=[5], survive=[4, 5], make_seed=seed)
