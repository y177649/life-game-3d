"""3次元ライフゲームのグライダー銃を見る（ルール 3,6/5 ＝ B5/S36）

48世代ごとに宇宙船を両側へ1隻ずつ撃ち出す。端のない空間で計算し、枠の中だけを表示する。
Space: 開始/停止   R: 最初から   矢印/ドラッグ: 回転   +/-: 速さ   Esc: 終了
実行: python viewer/lifegame3d_gun.py    （必要なもの: pip install numpy pygame）
"""
import json
import math
import os

import numpy as np
import pygame

import view3d

BIRTH, SURVIVE = (5,), (3, 6)
N = 100                       # 表示する枠の一辺
FAR = 120                     # 中心からこれより遠い宇宙船は計算から外す
FILE = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "search", "runs", "gun_3-6-5_p288_core.json")
B = 1 << 20                   # 座標を1つの整数にまとめるときの幅
NEAR = np.array([(x * B + y) * B + z for x in (-1, 0, 1) for y in (-1, 0, 1) for z in (-1, 0, 1)], np.int64)


def load():
    c = np.array(json.load(open(FILE, encoding="utf-8"))["cells"], np.int64)
    return c - (c.min(0) + c.max(0)) // 2                     # 中心を原点に


def step(c):
    """1世代進める。生きているセルとその隣だけを数えるので、空間に端がない。"""
    p = c + B // 2
    key = (p[:, 0] * B + p[:, 1]) * B + p[:, 2]
    k, n = np.unique((key[:, None] + NEAR).ravel(), return_counts=True)
    alive = np.isin(k, key)
    n = n - alive                                             # 自分を引く
    k = k[np.where(alive, np.isin(n, SURVIVE), np.isin(n, BIRTH))]
    return np.stack([k // B // B, k // B % B, k % B], 1) - B // 2


def drop_far(c):
    """遠くへ出た宇宙船を、すき間のところで丸ごと消す（途中で切ると、かけらが戻ってくることがあるため）"""
    for s in (1, -1):
        z = np.unique(c[:, 2] * s)
        i = np.nonzero((np.diff(z) > 4) & (z[:-1] > FAR))[0]
        if len(i):
            c = c[c[:, 2] * s <= z[i[0]]]
    return c


def project(p, yaw, pitch):
    """view3d.project の、大きな枠のためのもの"""
    x = p[:, 0] * math.cos(yaw) - p[:, 2] * math.sin(yaw)
    z = p[:, 0] * math.sin(yaw) + p[:, 2] * math.cos(yaw)
    y = p[:, 1] * math.cos(pitch) - z * math.sin(pitch)
    z = p[:, 1] * math.sin(pitch) + z * math.cos(pitch)
    f = 1900 / (z + 280)
    return view3d.W / 2 + x * f, view3d.H / 2 + y * f, z, f


def main():
    view3d.N, view3d.project = N, project
    pygame.init()
    screen = pygame.display.set_mode((view3d.W, view3d.H))
    clock = pygame.time.Clock()
    cells, gen, running, yaw, pitch, wait, last = load(), 0, True, 1.0, 0.35, 60, 0
    while True:
        for e in pygame.event.get():
            if e.type == pygame.QUIT or (e.type == pygame.KEYDOWN and e.key == pygame.K_ESCAPE):
                pygame.quit()
                return
            if e.type == pygame.KEYDOWN:
                if e.key == pygame.K_SPACE:
                    running = not running
                elif e.key == pygame.K_r:
                    cells, gen = load(), 0
                elif e.unicode in ("+", ";", "="):
                    wait = max(15, wait // 2)
                elif e.unicode == "-":
                    wait = min(1000, wait * 2)
            if e.type == pygame.MOUSEMOTION and e.buttons[0]:
                yaw += e.rel[0] * 0.01
                pitch += e.rel[1] * 0.01
        k = pygame.key.get_pressed()
        yaw += 0.03 * (k[pygame.K_RIGHT] - k[pygame.K_LEFT])
        pitch += 0.03 * (k[pygame.K_DOWN] - k[pygame.K_UP])
        now = pygame.time.get_ticks()
        if running and now - last >= wait:
            cells, gen, last = drop_far(step(cells)), gen + 1, now
        # view3d.draw は x, y, z の立方体を描く。銃の z（撃つ向き）を画面の横にする
        box = np.zeros((N, N, N), np.int8)
        p = cells + N // 2
        p = p[((p >= 0) & (p < N)).all(1)]
        box[tuple(p.T)] = 1
        screen.fill((15, 15, 25))
        view3d.draw(screen, box, yaw, pitch)
        pygame.display.set_caption(f"グライダー銃 3,6/5   {gen}世代   {len(cells)}セル   Space:停止 R:最初から +/-:速さ")
        pygame.display.flip()
        clock.tick(60)


if __name__ == "__main__":
    main()
