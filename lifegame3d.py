import pygame
from pygame.locals import *
import numpy as np
import sys
import math

N = 40          # 一辺のセル数（40×40×40）
W, H = 800, 800 # 画面サイズ

# ルール一覧：(名前, 誕生する隣の数, 生存する隣の数)  隣は最大26個
RULES = [
    ("B3/S23  (2D same rule)", [3], [2, 3]),
    ("B4/S4", [4], [4]),
    ("B5/S45  (Bays)", [5], [4, 5]),
    ("B6-7/S5-7  (crystal)", [6, 7], [5, 6, 7]),
    ("B5-7/S5-8", [5, 6, 7], [5, 6, 7, 8]),
]

# ルールを適用して次世代を作成する関数（端は反対側とつながるトーラス）
def rule(cells, birth, survive):
    # 3×3×3の範囲の合計を、軸ごとにずらして足すことで求める
    s = cells.astype(np.int8)
    for axis in range(3):
        s = s + np.roll(s, 1, axis) + np.roll(s, -1, axis)
    n = s - cells  # 自分自身を引くと、26個の隣接セルのうち生きている数
    born = (cells == 0) & np.isin(n, birth)
    stay = (cells == 1) & np.isin(n, survive)
    return (born | stay).astype(np.int8)

# 中央に立方体状のランダムな種をまく
def seed(size=12, density=0.3):
    cells = np.zeros((N, N, N), np.int8)
    a = (N - size) // 2
    cells[a:a + size, a:a + size, a:a + size] = np.random.random((size,) * 3) < density
    return cells

pygame.init()
screen = pygame.display.set_mode((W, H))
pygame.display.set_caption("3D Life Game 40x40x40")
font = pygame.font.SysFont("meiryo,yugothic,msgothic", 18)

cells = seed()
rule_no = 0
run = 0
gen = 1
yaw, pitch = 0.6, 0.45  # 視点の回転角
auto = 1                # 自動回転
dragging = False
clock = pygame.time.Clock()
last_step = 0
wait = 150  # 世代交代の間隔（ミリ秒）

# 立方体の枠（8頂点）
corners = np.array([[x, y, z] for x in (0, N) for y in (0, N) for z in (0, N)], float) - N / 2
edges = [(a, b) for a in range(8) for b in range(a + 1, 8)
         if bin(a ^ b).count("1") == 1]

def project(p):
    # p: (k,3) 中心が原点の座標 → 画面座標と奥行き
    cy, sy = math.cos(yaw), math.sin(yaw)
    cp, sp = math.cos(pitch), math.sin(pitch)
    x = p[:, 0] * cy - p[:, 2] * sy
    z = p[:, 0] * sy + p[:, 2] * cy
    y = p[:, 1] * cp - z * sp
    z = p[:, 1] * sp + z * cp
    f = 900 / (z + 110)  # 遠近法
    scale = 9.0
    return W / 2 + x * f * scale / 8, H / 2 + y * f * scale / 8, z, f

while True:
    now = pygame.time.get_ticks()
    if run == 1 and now - last_step >= wait:
        name, birth, survive = RULES[rule_no]
        cells = rule(cells, birth, survive)
        gen += 1
        last_step = now
    if auto:
        yaw += 0.004

    screen.fill((15, 15, 25))

    # 立方体の枠を描く
    sx, sy, _, _ = project(corners)
    for a, b in edges:
        pygame.draw.line(screen, (70, 70, 100), (sx[a], sy[a]), (sx[b], sy[b]))

    # 外から見えるセルだけ描く（6方向のどこかが空いているセル）
    inner = cells.copy()
    for axis in range(3):
        inner &= np.roll(cells, 1, axis) & np.roll(cells, -1, axis)
    visible = cells & (1 - inner)
    pts = np.argwhere(visible == 1)
    if len(pts):
        p = pts.astype(float) - N / 2 + 0.5
        px, py, pz, f = project(p)
        order = np.argsort(-pz)  # 奥から手前の順に描く（画家のアルゴリズム）
        size = np.maximum(2, (f * 0.85)).astype(int)
        # 高さで色相、奥行きで明るさを変える
        t = pts[:, 1] / (N - 1)
        light = np.clip(1.15 - (pz + N) / (2.2 * N), 0.35, 1.0)
        r = ((60 + 195 * (1 - t)) * light).astype(int)
        g = ((200 + 55 * t) * light).astype(int)
        b = ((90 + 165 * t) * light).astype(int)
        for i in order:
            s = size[i]
            screen.fill((r[i], g[i], b[i]), (int(px[i] - s / 2), int(py[i] - s / 2), s, s))

    for e in pygame.event.get():
        if e.type == KEYDOWN:
            if e.key == K_SPACE:
                run = 1 - run                      # 実行/停止
            elif e.key == K_r:
                cells = seed(); gen = 1            # 新しい種をまく
            elif e.key == K_c:
                cells = np.zeros((N, N, N), np.int8); gen = 1; run = 0
            elif e.key == K_a:
                auto = 1 - auto                    # 自動回転の切り替え
            elif K_1 <= e.key <= K_5:
                rule_no = e.key - K_1; cells = seed(); gen = 1
            elif e.key in (K_PLUS, K_EQUALS, K_KP_PLUS):
                wait = max(0, wait - 50)
            elif e.key in (K_MINUS, K_KP_MINUS):
                wait = min(1000, wait + 50)
            elif e.key == K_ESCAPE:
                pygame.quit(); sys.exit()
        if e.type == MOUSEBUTTONDOWN and e.button == 1:
            dragging = True
        if e.type == MOUSEBUTTONUP and e.button == 1:
            dragging = False
        if e.type == MOUSEMOTION and dragging:
            yaw += e.rel[0] * 0.01
            pitch = max(-1.5, min(1.5, pitch + e.rel[1] * 0.01))
        if e.type == QUIT:
            pygame.quit()
            sys.exit()

    keys = pygame.key.get_pressed()
    if keys[K_LEFT]: yaw -= 0.03
    if keys[K_RIGHT]: yaw += 0.03
    if keys[K_UP]: pitch = max(-1.5, pitch - 0.03)
    if keys[K_DOWN]: pitch = min(1.5, pitch + 0.03)

    lines = [
        ("running" if run else "stopped") + f"   generation : {gen}   live : {int(cells.sum())}",
        f"rule [{rule_no + 1}] {RULES[rule_no][0]}   wait {wait}ms",
        "Space:開始/停止  R:種まき  C:消去  1-5:ルール  A:自動回転",
        "矢印/ドラッグ:回転  +/-:速さ  Esc:終了",
    ]
    for i, s in enumerate(lines):
        screen.blit(font.render(s, True, (230, 230, 230)), (8, 6 + i * 24))
    pygame.display.update()
    clock.tick(60)
