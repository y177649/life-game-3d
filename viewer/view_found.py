"""見つけた形を一覧から選んで、3D で動かして見る（NumPy + Pygame）。

search/ships/ と search/runs/ の .rle3 をすべて一覧にする。ファイルに書いてあるルールで動かすので、
ルールの違う宇宙船もそのまま正しく動く。新しい .rle3 を置けば、次に起動したとき一覧に加わる。
空間に端はない（生きているセルとその隣だけを数える）。

  python viewer/view_found.py            # 一覧から選ぶ
  python viewer/view_found.py p80        # 名前の一部で直接開く

一覧：↑↓ で選び Enter（クリックでもよい）。Esc で終わる。
表示：Space 停止・再開、→ 1 世代（止めている間）、R 最初から、+/- 速さ、ドラッグか矢印で回す、
      ホイールで拡大・縮小、F 宇宙船を追う、N/P 次・前の形、Tab 一覧へ、Esc 終わる。
"""
import glob, json, math, os, re, sys

import numpy as np
import pygame

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
W, H = 1200, 820
B = 1 << 20                     # 座標を 1 つの整数にまとめるときの幅
NEAR = np.array([(x * B + y) * B + z for x in (-1, 0, 1) for y in (-1, 0, 1) for z in (-1, 0, 1)], np.int64)
KIND = {"gun": "銃", "ship": "宇宙船", "logic": "論理回路"}


def parse(path):
    return parse_text(open(path, encoding="utf-8").read())


def parse_text(text):
    """RLE3（Golly 3D.lua の形式）の文字列を読む。セルの座標と、生存・誕生の数を返す。"""
    lines = text.strip().splitlines()
    head = next(l for l in lines if l.startswith("x="))
    m = re.search(r"rule=3D([\d,.]*)/([\d,.]*)", head)
    nums = lambda s: tuple(int(v) for v in s.split(",") if v)
    survive, birth = nums(m.group(1)), nums(m.group(2))
    body = "".join(lines[lines.index(head) + 1:])
    S = []; x = y = z = 0
    for n, ch in re.findall(r"(\d*)([ob$/!])", body):
        n = int(n or 1)
        if ch == "o":
            S += [(x + i, y, z) for i in range(n)]; x += n
        elif ch == "b":
            x += n
        elif ch == "$":
            y += n; x = 0
        elif ch == "/":
            z += n; y = x = 0
        else:
            break
    c = np.array(S, np.int64)
    return c - (c.min(0) + c.max(0)) // 2, survive, birth


def catalog():
    """一覧を作る。宇宙船は ships.json の説明を使う。"""
    info = {}
    try:
        for s in json.load(open(os.path.join(ROOT, "search", "ships", "ships.json"), encoding="utf-8")):
            sp = max(abs(v) for v in s["disp"])
            g = math.gcd(sp, s["period"]); info[s["id"]] = f"周期 {s['period']}・速さ {(sp // g) if sp // g > 1 else ''}c/{s['period'] // g}" + ("・新しい" if s.get("kind") == "new" else "")
    except Exception:
        pass
    items = []
    for path in sorted(glob.glob(os.path.join(ROOT, "search", "ships", "*.rle3"))) + sorted(glob.glob(os.path.join(ROOT, "search", "runs", "*.rle3"))):
        name = os.path.basename(path)[:-5]
        kind = "ship" if "ships" in path or name.startswith("ship") else ("gun" if name.startswith("gun") else "logic")
        rule = re.search(r"rule=3D(\S+)", open(path, encoding="utf-8").read()).group(1)
        items.append(dict(path=path, name=name, kind=kind, rule=rule, note=info.get(name, "")))
    order = {"ship": 0, "gun": 1, "logic": 2}
    return sorted(items, key=lambda d: (order[d["kind"]], d["name"]))


def step(c, survive, birth):
    p = c + B // 2
    key = (p[:, 0] * B + p[:, 1]) * B + p[:, 2]
    k, n = np.unique((key[:, None] + NEAR).ravel(), return_counts=True)
    alive = np.isin(k, key); n = n - alive
    k = k[np.where(alive, np.isin(n, survive), np.isin(n, birth))]
    return np.stack([k // B // B, k // B % B, k % B], 1) - B // 2


def drop_far(c, far):
    """遠くへ出た宇宙船を、すき間のところで丸ごと消す（銃と回路のとき。途中で切ると、かけらが残ることがあるため）。"""
    for a in range(3):
        for s in (1, -1):
            if not len(c):
                return c
            v = np.unique(c[:, a] * s)
            i = np.nonzero((np.diff(v) > 4) & (v[:-1] > far))[0]
            if len(i):
                c = c[c[:, a] * s <= v[i[0]]]
    return c


def draw(screen, c, center, yaw, pitch, scale):
    if not len(c):
        return
    p = (c - center).astype(float)
    x = p[:, 0] * math.cos(yaw) - p[:, 2] * math.sin(yaw)
    z = p[:, 0] * math.sin(yaw) + p[:, 2] * math.cos(yaw)
    y = p[:, 1] * math.cos(pitch) - z * math.sin(pitch)
    z = p[:, 1] * math.sin(pitch) + z * math.cos(pitch)
    o = np.argsort(-z)                                       # 奥から描く
    sx, sy = W / 2 + x[o] * scale, H / 2 + 20 + y[o] * scale
    zz = z[o]; zr = max(1.0, float(np.ptp(zz)))
    t = (zz - zz.min()) / zr                                 # 0 = 手前、1 = 奥
    size = max(2, int(scale * 0.9))
    for X, Y, T in zip(sx, sy, t):
        g = int(235 - 150 * T)
        pygame.draw.rect(screen, (g // 3, g, 255 - int(90 * T)), (int(X) - size // 2, int(Y) - size // 2, size, size))


def menu(screen, font, small, items, sel):
    clock = pygame.time.Clock(); top = 0; rowh = 30; rows = (H - 140) // rowh
    while True:
        top = min(max(top, sel - rows + 1), sel)
        screen.fill((15, 15, 25))
        screen.blit(font.render("見つけた形（↑↓ で選んで Enter、Esc で終わる）", True, (230, 230, 240)), (30, 20))
        screen.blit(small.render(f"{len(items)} 個：search/ships/ と search/runs/ の .rle3", True, (150, 150, 170)), (30, 58))
        boxes = []
        for i in range(top, min(len(items), top + rows)):
            d = items[i]; yy = 100 + (i - top) * rowh; r = pygame.Rect(20, yy - 3, W - 40, rowh - 2); boxes.append((r, i))
            if i == sel:
                pygame.draw.rect(screen, (45, 60, 100), r)
            t = f"{KIND[d['kind']]:　<4}  {d['name']:<34}  ルール {d['rule']:<9}  {d['note']}"
            screen.blit(small.render(t, True, (240, 240, 250) if i == sel else (190, 190, 205)), (30, yy))
        pygame.display.flip()
        for e in pygame.event.get():
            if e.type == pygame.QUIT or (e.type == pygame.KEYDOWN and e.key == pygame.K_ESCAPE):
                return None
            if e.type == pygame.KEYDOWN:
                if e.key == pygame.K_DOWN:
                    sel = (sel + 1) % len(items)
                elif e.key == pygame.K_UP:
                    sel = (sel - 1) % len(items)
                elif e.key in (pygame.K_RETURN, pygame.K_KP_ENTER):
                    return sel
            if e.type == pygame.MOUSEBUTTONDOWN and e.button == 1:
                for r, i in boxes:
                    if r.collidepoint(e.pos):
                        return i
            if e.type == pygame.MOUSEWHEEL:
                sel = max(0, min(len(items) - 1, sel - e.y))
        clock.tick(60)


def show(screen, small, d, solo=False):
    """1 つの形を動かす。戻り値：'menu'、'next'、'prev'、'quit'。solo なら一覧・次・前はない"""
    c0, survive, birth = parse_text(d["text"]) if "text" in d else parse(d["path"]); ext = int(np.ptp(c0, 0).max()) + 1
    far = ext // 2 + 40; follow = d["kind"] == "ship"
    base = min(W, H) * 0.55 / max(ext, 6)
    cells, gen, running, yaw, pitch, wait, last, zoom = c0, 0, True, 0.8, 0.45, 80, 0, 1.0
    clock = pygame.time.Clock(); center = np.zeros(3)
    rule = f"{','.join(map(str, survive))}/{','.join(map(str, birth))}"
    while True:
        adv = False
        for e in pygame.event.get():
            if e.type == pygame.QUIT:
                return "quit"
            if e.type == pygame.KEYDOWN:
                if e.key == pygame.K_ESCAPE:
                    return "quit"
                if e.key == pygame.K_TAB and not solo:
                    return "menu"
                if e.key == pygame.K_n and not solo:
                    return "next"
                if e.key == pygame.K_p and not solo:
                    return "prev"
                if e.key == pygame.K_SPACE:
                    running = not running
                elif e.key == pygame.K_r:
                    cells, gen = c0, 0
                elif e.key == pygame.K_f:
                    follow = not follow
                elif e.key == pygame.K_RIGHT and not running:
                    adv = True
                elif e.unicode in ("+", ";", "="):
                    wait = max(10, wait // 2)
                elif e.unicode == "-":
                    wait = min(2000, wait * 2)
            if e.type == pygame.MOUSEMOTION and e.buttons[0]:
                yaw += e.rel[0] * 0.01; pitch += e.rel[1] * 0.01
            if e.type == pygame.MOUSEWHEEL:
                zoom *= 1.15 ** e.y
        k = pygame.key.get_pressed()
        if running:
            yaw += 0.03 * (k[pygame.K_RIGHT] - k[pygame.K_LEFT])
        pitch += 0.03 * (k[pygame.K_DOWN] - k[pygame.K_UP])
        now = pygame.time.get_ticks()
        if (running and now - last >= wait) or adv:
            cells = step(cells, survive, birth); gen += 1; last = now
            if not follow:
                cells = drop_far(cells, far)
        if follow and len(cells):
            center = center * 0.8 + cells.mean(0) * 0.2     # なめらかに追う
        elif not follow:
            center = np.zeros(3)
        screen.fill((15, 15, 25))
        draw(screen, cells, center, yaw, pitch, base * zoom)
        lines = [f"{KIND[d['kind']]}  {d['name']}   ルール {rule}（生存/誕生）   {gen} 世代   {len(cells)} セル" + ("   追っている" if follow else "") + ("" if running else "   停止中"),
                 "Space 停止  → 1 世代（停止中）  R 最初から  +/- 速さ  ドラッグ・矢印 回す  ホイール 拡大  F 追う  " + ("Esc 終わる" if solo else "N/P 次・前  Tab 一覧  Esc 終わる")]
        if d["note"]:
            lines.insert(1, d["note"])
        for i, t in enumerate(lines):
            screen.blit(small.render(t, True, (225, 225, 235) if i == 0 else (150, 150, 170)), (16, 10 + i * 26))
        if not len(cells):
            screen.blit(small.render("セルがなくなった（R で最初から）", True, (240, 160, 120)), (16, H - 40))
        pygame.display.set_caption(f"見つけた形：{d['name']}")
        pygame.display.flip()
        clock.tick(60)


def fonts():
    fname = next((n for n in ("meiryo", "yugothic", "msgothic") if pygame.font.match_font(n)), None)
    return pygame.font.SysFont(fname, 26), pygame.font.SysFont(fname, 18)


def play(name, kind, note, text):
    """1 つの形だけを開く（viewer/found/ の実行ファイルから使う）。"""
    pygame.init(); screen = pygame.display.set_mode((W, H)); _, small = fonts()
    show(screen, small, dict(name=name, kind=kind, note=note, text=text), solo=True); pygame.quit()


def main():
    items = catalog()
    if not items:
        print("search/ships/ と search/runs/ に .rle3 がない"); return
    pygame.init()
    screen = pygame.display.set_mode((W, H)); pygame.display.set_caption("見つけた形")
    font, small = fonts()
    sel = None; last = 0
    if len(sys.argv) > 1:
        sel = next((i for i, d in enumerate(items) if sys.argv[1].lower() in d["name"].lower()), None)
    while True:
        if sel is None:
            sel = menu(screen, font, small, items, last)
            if sel is None:
                break
        last = sel; r = show(screen, small, items[sel])
        if r == "quit":
            break
        sel = None if r == "menu" else (sel + (1 if r == "next" else -1)) % len(items)
    pygame.quit()


if __name__ == "__main__":
    main()
