"""3次元ライフゲームの計算と表示（lifegame3d_*.py から使う共通部分）

Space: 開始/停止   R: 種をまき直す   矢印/ドラッグ: 回転   Esc: 終了
"""
import math
import sys

import numpy as np
import pygame

N = 40
W = H = 800


def step(cells, birth, survive):
    """1世代進める。端は反対側とつながる（トーラス）。"""
    s = cells.copy()
    for axis in range(3):  # 軸ごとに ±1 ずらして足すと 3×3×3 の合計になる
        s = s + np.roll(s, 1, axis) + np.roll(s, -1, axis)
    n = s - cells          # 自分を引くと、生きている隣（最大26）の数
    born = (cells == 0) & np.isin(n, birth)
    stay = (cells == 1) & np.isin(n, survive)
    return (born | stay).astype(np.int8)


def project(p, yaw, pitch):
    """回転して遠近法で画面に写す。戻り値は x, y, 奥行き, 拡大率。"""
    x = p[:, 0] * math.cos(yaw) - p[:, 2] * math.sin(yaw)
    z = p[:, 0] * math.sin(yaw) + p[:, 2] * math.cos(yaw)
    y = p[:, 1] * math.cos(pitch) - z * math.sin(pitch)
    z = p[:, 1] * math.sin(pitch) + z * math.cos(pitch)
    f = 1000 / (z + 110)
    return W / 2 + x * f, H / 2 + y * f, z, f


def draw(screen, cells, yaw, pitch):
    # 立方体の枠
    c = np.array([[x, y, z] for x in (0, N) for y in (0, N) for z in (0, N)], float) - N / 2
    sx, sy, _, _ = project(c, yaw, pitch)
    for a in range(8):
        for b in range(a + 1, 8):
            if bin(a ^ b).count("1") == 1:
                pygame.draw.line(screen, (70, 70, 100), (sx[a], sy[a]), (sx[b], sy[b]))

    # 6方向すべて埋まった内側のセルは見えないので描かない
    inner = cells.copy()
    for axis in range(3):
        inner &= np.roll(cells, 1, axis) & np.roll(cells, -1, axis)
    pts = np.argwhere(cells & (1 - inner))
    if len(pts) == 0:
        return
    px, py, pz, f = project(pts - N / 2 + 0.5, yaw, pitch)
    t = pts[:, 1] / (N - 1)                                  # 高さで色を変える
    light = np.clip(1.15 - (pz + N) / (2.2 * N), 0.35, 1.0)  # 奥ほど暗く
    rgb = np.stack([60 + 195 * (1 - t), 200 + 55 * t, 90 + 165 * t], 1) * light[:, None]
    for i in np.argsort(-pz):                                # 奥から順に描く
        s = max(2, int(f[i] * 0.95))
        screen.fill(rgb[i].astype(int), (int(px[i] - s / 2), int(py[i] - s / 2), s, s))


def run(title, birth, survive, make_seed, interval=150):
    pygame.init()
    screen = pygame.display.set_mode((W, H))
    pygame.display.set_caption(title)
    font = pygame.font.SysFont("meiryo,yugothic,msgothic", 18)
    clock = pygame.time.Clock()

    cells, gen, running = make_seed(), 1, True
    yaw, pitch, last = 0.6, 0.45, 0

    while True:
        for e in pygame.event.get():
            if e.type == pygame.QUIT or (e.type == pygame.KEYDOWN and e.key == pygame.K_ESCAPE):
                pygame.quit()
                sys.exit()
            if e.type == pygame.KEYDOWN and e.key == pygame.K_SPACE:
                running = not running
            if e.type == pygame.KEYDOWN and e.key == pygame.K_r:
                cells, gen = make_seed(), 1
            if e.type == pygame.MOUSEMOTION and e.buttons[0]:
                yaw += e.rel[0] * 0.01
                pitch = max(-1.5, min(1.5, pitch + e.rel[1] * 0.01))
        keys = pygame.key.get_pressed()
        yaw += 0.004 + 0.03 * (keys[pygame.K_RIGHT] - keys[pygame.K_LEFT])
        pitch = max(-1.5, min(1.5, pitch + 0.03 * (keys[pygame.K_DOWN] - keys[pygame.K_UP])))

        now = pygame.time.get_ticks()
        if running and now - last >= interval:
            cells, gen, last = step(cells, birth, survive), gen + 1, now

        screen.fill((15, 15, 25))
        draw(screen, cells, yaw, pitch)
        lines = [f"{title}   世代 {gen}   生存 {int(cells.sum())}",
                 "Space:開始/停止  R:種まき直し  矢印/ドラッグ:回転  Esc:終了"]
        for i, s in enumerate(lines):
            screen.blit(font.render(s, True, (230, 230, 230)), (8, 6 + i * 24))
        pygame.display.update()
        clock.tick(60)
