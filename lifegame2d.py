"""2次元ライフゲーム（NumPy + Pygame）

左クリック/ドラッグ: セルを描く   右クリック/ドラッグ: セルを消す
Space: 開始/停止   N: 1世代だけ進める   R: ランダム   C: 消去
+/-: 速さ   Esc: 終了
"""
import sys

import numpy as np
import pygame

N = 40        # 一辺のセル数
CELL = 20     # 1セルのピクセル数
TOP = 30      # 上部の情報表示エリアの高さ


def step(board):
    """B3/S23 で1世代進める。盤面の外は常に死んでいるものとして扱う。"""
    padded = np.pad(board, 1)
    # 自分を中心とした3×3の合計から自分を引くと、生きている隣の数になる
    total = sum(padded[1 + dy:1 + dy + N, 1 + dx:1 + dx + N]
                for dy in (-1, 0, 1) for dx in (-1, 0, 1))
    neighbors = total - board
    born = (board == 0) & (neighbors == 3)
    survive = (board == 1) & ((neighbors == 2) | (neighbors == 3))
    return (born | survive).astype(np.uint8)


def cell_at(pos):
    x, y = pos[0] // CELL, (pos[1] - TOP) // CELL
    return (x, y) if 0 <= x < N and 0 <= y < N else None


def main():
    pygame.init()
    screen = pygame.display.set_mode((N * CELL, N * CELL + TOP))
    pygame.display.set_caption("Life Game 2D")
    font = pygame.font.SysFont("meiryo,yugothic,msgothic", 16)
    clock = pygame.time.Clock()

    board = np.zeros((N, N), np.uint8)
    running = False
    generation = 1
    interval = 200  # ミリ秒
    last = 0
    paint = None    # ドラッグ中に書き込む値（1 or 0）

    while True:
        for e in pygame.event.get():
            if e.type == pygame.QUIT or (e.type == pygame.KEYDOWN and e.key == pygame.K_ESCAPE):
                pygame.quit()
                sys.exit()
            if e.type == pygame.KEYDOWN:
                if e.key == pygame.K_SPACE:
                    running = not running
                elif e.key == pygame.K_n and not running:
                    board = step(board)
                    generation += 1
                elif e.key == pygame.K_r:
                    board = (np.random.random((N, N)) < 0.25).astype(np.uint8)
                    generation = 1
                elif e.key == pygame.K_c:
                    board[:] = 0
                    generation = 1
                    running = False
                elif e.key in (pygame.K_PLUS, pygame.K_EQUALS, pygame.K_KP_PLUS):
                    interval = max(0, interval - 50)
                elif e.key in (pygame.K_MINUS, pygame.K_KP_MINUS):
                    interval = min(1000, interval + 50)
            if e.type == pygame.MOUSEBUTTONDOWN and e.button in (1, 3):
                paint = 1 if e.button == 1 else 0
            if e.type == pygame.MOUSEBUTTONUP:
                paint = None
            if e.type in (pygame.MOUSEBUTTONDOWN, pygame.MOUSEMOTION) and paint is not None:
                c = cell_at(e.pos)
                if c:
                    board[c[1], c[0]] = paint

        now = pygame.time.get_ticks()
        if running and now - last >= interval:
            board = step(board)
            generation += 1
            last = now

        screen.fill((250, 250, 250))
        for y, x in np.argwhere(board == 1):
            screen.fill((40, 190, 90), (x * CELL, TOP + y * CELL, CELL, CELL))
        for i in range(N + 1):  # マス目の線
            pygame.draw.line(screen, (225, 225, 225), (i * CELL, TOP), (i * CELL, TOP + N * CELL))
            pygame.draw.line(screen, (225, 225, 225), (0, TOP + i * CELL), (N * CELL, TOP + i * CELL))
        status = (f"{'実行中' if running else '停止中'}  世代 {generation}  生存 {int(board.sum())}  "
                  f"間隔 {interval}ms   Space:開始/停止 N:1歩 R:ランダム C:消去")
        screen.blit(font.render(status, True, (30, 30, 30)), (6, 5))
        pygame.display.update()
        clock.tick(60)


if __name__ == "__main__":
    main()
