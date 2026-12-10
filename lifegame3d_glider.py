"""3次元ライフゲーム：Bays 4555（B5/S45）のグライダー

Bays (1987) の図8にある10セルのグライダー。4世代で元の形に戻り、
そのとき Y と Z の方向に1マスずつ進んでいる（X 方向には動かない）。
向きを変えた4つのグライダーを、互いにぶつからないように飛ばす。
端は反対側とつながっているので、160世代ごとに元の位置に戻ってくる。
"""
import numpy as np

import view3d

N = view3d.N

# グライダー（x, y, z）。4世代ごとに +Y, +Z へ1マス進む
GLIDER = np.array([
    [0, 0, 0], [0, 0, 1],
    [1, 0, 2], [1, 1, 0], [1, 1, 1],
    [2, 0, 2], [2, 1, 0], [2, 1, 1],
    [3, 0, 0], [3, 0, 1],
])


def place(cells, pos, axes=(0, 1, 2), flip=(1, 1, 1)):
    """軸を入れ替えたり反転したりして、向きを変えたグライダーを置く。"""
    g = GLIDER[:, axes] * np.array(flip)
    g = g - g.min(0) + np.array(pos)
    cells[g[:, 0] % N, g[:, 1] % N, g[:, 2] % N] = 1


def seed():
    # 4つのグライダーを、互いにぶつからない位置と向きで置く
    cells = np.zeros((N, N, N), np.int8)
    place(cells, (26, 32, 0), flip=(1, -1, 1))                    # −Y+Z へ進む
    place(cells, (25, 11, 39), axes=(1, 0, 2), flip=(-1, -1, -1))  # −X−Z へ進む
    place(cells, (22, 16, 5), axes=(1, 2, 0), flip=(-1, -1, -1))   # −X−Y へ進む
    place(cells, (5, 39, 7), flip=(1, 1, -1))                     # +Y−Z へ進む
    return cells


view3d.run("3D  Bays 4555 グライダー", birth=[5], survive=[4, 5], make_seed=seed, interval=80)
