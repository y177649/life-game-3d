"""3D の宇宙船と銃を、解説つきの動画のコマ（PNG）にする

2D ライフゲームのデモ動画（1920×1080、左に盤面、右に解説と数字）と同じ画面の作り。
コマと、それぞれの表示時間（frames.json）を書き出す。MP4 にするのは make_video.ps1（Windows の動画機能）。

使い方:
  python make_video.py ship OUTDIR    ルール 5,7/6 の宇宙船 S1（周期 14、14 世代で 4 マス）
  python make_video.py gun  OUTDIR    ルール 3,6/5 の銃（48 世代ごとに左右へ宇宙船を 1 隻ずつ）
  python make_video.py ships4 OUTDIR  フォーラムで新しいと認められた宇宙船 4 つ（4 場面、60 秒）
  python make_video.py guns2 OUTDIR   ルール 3,6/5 の銃 2 つ（2 場面、40 秒）
"""
import json
import math
import os
import sys

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
import numpy as np   # noqa: E402
import pygame        # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
W, H = 1920, 1080
BG = (13, 22, 40)
LINE = (42, 58, 82)
WHITE = (255, 255, 255)
SUB = (184, 196, 212)
DIM = (154, 166, 184)
GREEN = (126, 224, 154)
PILL = (30, 58, 64)
FONT_B = "C:/Windows/Fonts/YuGothB.ttc"
FONT_M = "C:/Windows/Fonts/YuGothM.ttc"
_fonts = {}


def font(size, bold=False):
    k = (size, bold)
    if k not in _fonts:
        _fonts[k] = pygame.font.Font(FONT_B if bold else FONT_M, size)
    return _fonts[k]


def text(s, txt, pos, size, color=WHITE, bold=False, anchor="topleft"):
    img = font(size, bold).render(txt, True, color)
    r = img.get_rect(**{anchor: pos})
    s.blit(img, r)
    return r


# ---------- 計算（端のない空間。必要なだけ広げる） ----------
def parse(rule):
    sv, bv = rule.split("/")
    return {int(x) for x in sv.split(",")}, {int(x) for x in bv.split(",")}


def step(cells, S, B):
    """cells: (n,3) の整数配列 → 次の世代"""
    if len(cells) == 0:
        return cells
    lo = cells.min(0) - 1
    g = np.zeros(cells.max(0) - lo + 2, np.uint8)
    g[tuple((cells - lo).T)] = 1
    n = np.zeros(g.shape, np.uint8)
    p = np.pad(g, 1)
    for dx in (0, 1, 2):
        for dy in (0, 1, 2):
            for dz in (0, 1, 2):
                n += p[dx:dx + g.shape[0], dy:dy + g.shape[1], dz:dz + g.shape[2]]
    n -= g
    alive = np.isin(n, list(S)) & (g == 1) | np.isin(n, list(B)) & (g == 0)
    return np.argwhere(alive) + lo


# ---------- 立方体の描画（平行投影、見える面だけ、奥から） ----------
FACES = {  # 法線: 4 つの角（単位立方体）
    (1, 0, 0): [(1, 0, 0), (1, 1, 0), (1, 1, 1), (1, 0, 1)],
    (-1, 0, 0): [(0, 0, 0), (0, 0, 1), (0, 1, 1), (0, 1, 0)],
    (0, 1, 0): [(0, 1, 0), (0, 1, 1), (1, 1, 1), (1, 1, 0)],
    (0, -1, 0): [(0, 0, 0), (1, 0, 0), (1, 0, 1), (0, 0, 1)],
    (0, 0, 1): [(0, 0, 1), (1, 0, 1), (1, 1, 1), (0, 1, 1)],
    (0, 0, -1): [(0, 0, 0), (0, 1, 0), (1, 1, 0), (1, 0, 0)],
}
LIGHT = np.array([0.35, 0.85, 0.4])
LIGHT = LIGHT / np.linalg.norm(LIGHT)


def rot(yaw, pitch):
    cy, sy, cp, sp = math.cos(yaw), math.sin(yaw), math.cos(pitch), math.sin(pitch)
    Ry = np.array([[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]])
    Rx = np.array([[1, 0, 0], [0, cp, -sp], [0, sp, cp]])
    return Rx @ Ry


class View:
    """world 座標 → 画面。center を rect の中央に、scale ピクセル/セル"""

    def __init__(self, rect, center, scale, yaw, pitch):
        self.rect, self.c, self.k = pygame.Rect(rect), np.asarray(center, float), scale
        self.R = rot(yaw, pitch)

    def to_screen(self, p):
        q = (np.asarray(p, float) - self.c) @ self.R.T
        return np.stack([self.rect.centerx + q[..., 0] * self.k, self.rect.centery - q[..., 1] * self.k, q[..., 2]], -1)

    def box(self, s, lo, hi, color=(205, 210, 218)):
        lo, hi = np.asarray(lo, float), np.asarray(hi, float)
        cs = np.array([[x, y, z] for x in (lo[0], hi[0]) for y in (lo[1], hi[1]) for z in (lo[2], hi[2])])
        p = self.to_screen(cs)
        for a in range(8):
            for b in range(a + 1, 8):
                if bin(a ^ b).count("1") == 1:
                    pygame.draw.aaline(s, color, p[a, :2], p[b, :2])

    def cubes(self, s, cells, base=(0, 200, 0)):
        if len(cells) == 0:
            return
        cells = np.asarray(cells)
        occ = set(map(tuple, cells.tolist()))
        polys = []
        base = np.array(base, float)
        for n, corners in FACES.items():
            nv = self.R @ np.array(n, float)
            if nv[2] <= 1e-6:            # 向こう向きの面
                continue
            shade = 0.62 + 0.38 * max(0.0, float(np.array(n) @ LIGHT))
            col = tuple(int(v) for v in np.clip(base * shade + (1 - shade) * 0, 0, 255))
            keep = [c for c in cells.tolist() if (c[0] + n[0], c[1] + n[1], c[2] + n[2]) not in occ]
            if not keep:
                continue
            k = np.asarray(keep, float)
            pts = self.to_screen(k[:, None, :] + np.asarray(corners, float)[None])
            depth = pts[..., 2].mean(1)
            for i in range(len(k)):
                polys.append((depth[i], pts[i, :, :2], col))
        polys.sort(key=lambda t: t[0])  # 奥（z が小さい）から
        edge = tuple(int(v * 0.55) for v in base)
        for _, p, col in polys:
            pygame.draw.polygon(s, col, p)
            if self.k >= 7:
                pygame.draw.lines(s, edge, True, p, 1)


# ---------- 画面の枠 ----------
def frame_base(sub_title, label, heading, desc, rule_line, notes):
    s = pygame.Surface((W, H))
    s.fill(BG)
    pygame.draw.rect(s, GREEN, (66, 54, 8, 60), border_radius=3)
    r = text(s, "3次元ライフゲーム", (96, 84), 60, WHITE, True, "midleft")
    text(s, sub_title, (r.right + 40, 88), 28, SUB, False, "midleft")
    text(s, "Python + Pygame", (1660, 88), 28, SUB, False, "midright")
    pygame.draw.line(s, LINE, (66, 136), (1856, 136), 2)
    pygame.draw.rect(s, (58, 74, 102), (66, 164, 808, 810), 4, border_radius=12)
    pygame.draw.rect(s, WHITE, (70, 168, 800, 802), border_radius=9)
    text(s, label, (940, 184), 22, GREEN, True)
    text(s, heading, (940, 228), 46, WHITE, True)
    for i, d in enumerate(desc):
        text(s, d, (940, 300 + i * 44), 26, SUB)
    pygame.draw.line(s, LINE, (940, 392), (1856, 392), 2)
    text(s, "世代", (944, 420), 24, DIM)
    text(s, "生存セル", (1256, 420), 24, DIM)
    pygame.draw.line(s, LINE, (940, 546), (1856, 546), 2)
    for i, n in enumerate(notes):
        text(s, n, (944, 922 + i * 34), 22, DIM)
    text(s, rule_line, (66, 994), 24, SUB)
    pygame.draw.rect(s, LINE, (66, 1042, 1790, 8), border_radius=4)
    return s


def frame_dynamic(s, gen, cells, pill, progress, status):
    text(s, f"{status}   generation : {gen}", (82, 176), 18, (0, 0, 0), True)
    text(s, f"{gen:03d}", (940, 452), 84, WHITE, True)
    text(s, f"{cells}", (1252, 452), 84, GREEN, True)
    r = pygame.Rect(0, 0, 250, 62)
    r.topright = (1856, 432)
    pygame.draw.rect(s, PILL, r, border_radius=31)
    text(s, pill, r.center, 24, (170, 230, 200), True, "center")
    pygame.draw.rect(s, GREEN, (66, 1042, max(8, int(1790 * progress)), 8), border_radius=4)


def zoom_box(s, rect, caption):
    pygame.draw.rect(s, WHITE, rect)
    text(s, caption, (rect[0], rect[1] + rect[3] + 18), 26, WHITE, True)


def center_of(cells):
    c = np.asarray(cells)
    return (c.min(0) + c.max(0) + 1) / 2


# ---------- 宇宙船 ----------
def make_ship(out):
    d = json.load(open(os.path.join(HERE, "ships", "ships.json"), encoding="utf-8"))
    ship = next(x for x in d if x["id"] == "S1-57-6-p14")
    S, B = parse(ship["rule"])
    N = (20, 20, 44)
    cells = np.asarray(ship["cells"]) + np.array([9, 7, 3])
    run_gens, gps = 112, 4
    base = frame_base("3D Life（Carter Bays のルール）", "3D SPACESHIP",
                      "3次元のグライダー（宇宙船）",
                      ["14世代ごとに、4マス進みます。", "ConwayLife フォーラムで新しい形と認められました。"],
                      "誕生：隣接6個　生存：隣接5個か7個　それ以外は死亡（隣は上下・斜めを含む26マス）",
                      [f"{N[0]} × {N[1]} × {N[2]} セル  /  1世代 = {1 / gps:g}秒", "ルール 5,7/6（Bays の主なルールの1つ）、30セル"])
    text(base, "移動する形を拡大", (944, 568), 24, DIM)
    zr = (962, 618, 228, 228)
    zoom_box(base, zr, "")
    text(base, "初期位置から進んだ距離", (1300, 660), 26, SUB)
    text(base, "※ 14世代単位で比較", (1300, 820), 22, DIM)
    big = View((70, 168, 800, 802), np.array(N) / 2, 16, math.radians(-38), math.radians(24))
    z0 = cells[:, 2].min()
    frames, gen, cur = [], 0, cells
    total = 2 + run_gens / gps + 2
    t = 0.0
    plan = [("setting", 0, 2.0)] + [("running", g, 1 / gps) for g in range(1, run_gens + 1)] + [("setting", run_gens, 2.0)]
    for i, (status, g, dur) in enumerate(plan):
        while gen < g:
            cur = step(cur, S, B)
            gen += 1
        s = base.copy()
        big.box(s, (0, 0, 0), N)
        big.cubes(s, cur)
        zv = View(zr, center_of(cur), 22, math.radians(-38), math.radians(24))
        clip = s.subsurface(zr)
        zv.rect = pygame.Rect(0, 0, zr[2], zr[3])
        zv.cubes(clip, cur)
        moved = (cur[:, 2].min() - z0) // 4 * 4 if g % 14 == 0 else None
        if g % 14 == 0:
            make_ship.last = moved
        m = getattr(make_ship, "last", 0)
        text(s, f"{m} マス", (1300, 712), 46, WHITE, True)
        pill = "初期配置" if i == 0 else ("停止して観察" if status == "setting" else f"実行中  /  {gps}世代毎秒")
        frame_dynamic(s, g, len(cur), pill, (t + dur) / total, status)
        t += dur
        name = f"f{i:04d}.png"
        pygame.image.save(s, os.path.join(out, name))
        frames.append({"file": name, "dur": dur})
    return frames


# ---------- 銃 ----------
def make_gun(out):
    g0 = json.load(open(os.path.join(HERE, "runs", "gun_3-6-5_p288_core.json"), encoding="utf-8"))
    S, B = parse(g0["rule"])
    cells = np.asarray(g0["cells"])
    c0 = center_of(cells)
    run_gens, gps = 208, 8
    L, Wd = 120, 40
    base = frame_base("3D Life（Carter Bays のルール）", "3D GLIDER GUN",
                      "宇宙船を出し続ける「銃」",
                      ["48世代ごとに、左右へ1隻ずつ宇宙船を出します。", "宇宙船が増え続けるので、セルの数も増え続けます。"],
                      "誕生：隣接5個　生存：隣接3個か6個　それ以外は死亡（隣は上下・斜めを含む26マス）",
                      [f"表示は中心の {Wd} × {Wd} × {L} セル  /  1世代 = {1 / gps:g}秒", "計算は端のない空間。生存セルは枠の外へ出た宇宙船も含みます"])
    text(base, "パターンを拡大", (944, 568), 24, DIM)
    zr1, zr2 = (962, 618, 228, 228), (1380, 618, 228, 228)
    zoom_box(base, zr1, "銃の本体：48世代ごと")
    zoom_box(base, zr2, "出ていく宇宙船：周期20")
    lo = c0 - np.array([Wd / 2, Wd / 2, L / 2])
    big = View((70, 168, 800, 802), c0, 5.9, math.radians(-62), math.radians(20))
    plan = [("setting", 0, 2.0)] + [("running", g, 1 / gps) for g in range(1, run_gens + 1)] + [("setting", run_gens, 2.0)]
    total = sum(p[2] for p in plan)
    frames, gen, cur, t = [], 0, cells, 0.0
    ship_last = None
    for i, (status, g, dur) in enumerate(plan):
        while gen < g:
            cur = step(cur, S, B)
            gen += 1
        s = base.copy()
        inside = np.all((cur >= lo) & (cur < lo + [Wd, Wd, L]), 1)
        big.box(s, lo, lo + [Wd, Wd, L])
        big.cubes(s, cur[inside])
        core = cur[np.abs(cur[:, 2] + 0.5 - c0[2]) <= 16]
        zv = View((0, 0, zr1[2], zr1[3]), c0, 5.6, math.radians(-62), math.radians(20))
        zv.cubes(s.subsurface(zr1), core)
        far = cur[cur[:, 2] + 0.5 - c0[2] > 26]
        if len(far):  # 一番手前（中心に近い）の宇宙船
            zmin = far[:, 2].min()
            sh = far[far[:, 2] <= zmin + 12]
            ship_last = sh
        if ship_last is not None:
            sv = View((0, 0, zr2[2], zr2[3]), center_of(ship_last), 9, math.radians(-62), math.radians(20))
            sv.cubes(s.subsurface(zr2), ship_last)
        pill = "初期配置" if i == 0 else ("停止して観察" if status == "setting" else f"実行中  /  {gps}世代毎秒")
        frame_dynamic(s, g, len(cur), pill, (t + dur) / total, status)
        t += dur
        name = f"f{i:04d}.png"
        pygame.image.save(s, os.path.join(out, name))
        frames.append({"file": name, "dur": dur})
    return frames


# ---------- 宇宙船 4 つ（1 本の動画、4 場面） ----------
SHIPS4 = [
    ("S1-57-6-p14", ["14世代ごとに、4マス進みます（速さ 2c/7）。", "進むたびに、鏡に映したように形が入れ替わります。"]),
    ("S2-25-5-p4", ["4世代ごとに、1マス進みます（速さ c/4）。", "めったに現れない形です（5,500万個の種で4回）。"]),
    ("S3-58-5-p8", ["8世代ごとに、2つの軸の方向へ4マスずつ進みます。", "斜めに動く宇宙船です（速さ c/2）。"]),
    ("S4-57-6-p8", ["8世代ごとに、4マス進みます（速さ c/2）。", "S1 と同じルール 5,7/6 の、速い宇宙船です。"]),
]


def rule_text(rule):
    S, B = parse(rule)
    j = lambda xs: "か".join(f"{x}" for x in sorted(xs)) + "個"
    return f"誕生：隣接{j(B)}　生存：隣接{j(S)}　それ以外は死亡（隣は上下・斜めを含む26マス）"


def make_ships4(out):
    d = {x["id"]: x for x in json.load(open(os.path.join(HERE, "ships", "ships.json"), encoding="utf-8"))}
    gps, run_gens, t_in, t_out = 6, 72, 1.5, 1.5
    per = t_in + run_gens / gps + t_out
    total = per * len(SHIPS4)
    yaw, pitch = math.radians(-38), math.radians(24)
    frames, t, idx = [], 0.0, 0
    for k, (sid, desc) in enumerate(SHIPS4):
        sh = d[sid]
        yaw = math.radians(-72 if sid.startswith("S3") else -38)
        S, B = parse(sh["rule"])
        P, disp = sh["period"], np.array(sh["disp"])
        hist = [np.asarray(sh["cells"])]
        for _ in range(run_gens):
            hist.append(step(hist[-1], S, B))
        allc = np.concatenate(hist)
        lo, hi = allc.min(0) - 3, allc.max(0) + 4
        N = hi - lo
        cen = (lo + hi) / 2
        corners = np.array([[x, y, z] for x in (lo[0], hi[0]) for y in (lo[1], hi[1]) for z in (lo[2], hi[2])], float)
        q = (corners - cen) @ rot(yaw, pitch).T
        scale = min(22.0, 700 / max(np.ptp(q[:, 0]), np.ptp(q[:, 1])))
        big = View((70, 168, 800, 802), cen, scale, yaw, pitch)
        zmax = max(np.ptp(h[:, i]) + 1 for h in hist for i in range(3))
        base = frame_base("3D Life（Carter Bays のルール）", f"{k + 1:02d} / {len(SHIPS4):02d}   NEW SPACESHIP {sid[:2]}",
                          f"宇宙船 {sid[:2]}：ルール {sh['rule']}", desc, rule_text(sh["rule"]),
                          [f"{N[0]} × {N[1]} × {N[2]} セル  /  1世代 = {1 / gps:.3g}秒",
                           f"周期 {P}、{sh['population']}セル。ConwayLife フォーラムで新しいと認められた4つ（2026年12月）"])
        text(base, "移動する形を拡大", (944, 568), 24, DIM)
        zr = (962, 618, 228, 228)
        zoom_box(base, zr, "")
        text(base, "初期位置から進んだ距離", (1300, 660), 26, SUB)
        text(base, f"※ {P}世代単位で比較", (1300, 820), 22, DIM)
        diag = int((disp != 0).sum()) > 1
        plan = [("setting", 0, t_in)] + [("running", g, 1 / gps) for g in range(1, run_gens + 1)] + [("setting", run_gens, t_out)]
        moved = 0
        for i, (status, g, dur) in enumerate(plan):
            cur = hist[g]
            s = base.copy()
            big.box(s, lo, hi)
            big.cubes(s, cur)
            zv = View((0, 0, zr[2], zr[3]), center_of(cur), min(22.0, 150 / zmax), yaw, pitch)
            zv.cubes(s.subsurface(zr), cur)
            if g % P == 0:
                moved = int(abs(disp).max()) * (g // P)
            text(s, f"{moved} マス" if not diag else f"2つの軸に {moved} マスずつ", (1300, 712), 46 if not diag else 40, WHITE, True)
            pill = "初期配置" if i == 0 else ("停止して観察" if i == len(plan) - 1 else f"実行中  /  {gps}世代毎秒")
            frame_dynamic(s, g, len(cur), pill, (t + dur) / total, status)
            t += dur
            name = f"f{idx:04d}.png"
            idx += 1
            pygame.image.save(s, os.path.join(out, name))
            frames.append({"file": name, "dur": dur})
    return frames


# ---------- 銃 2 つ（1 本の動画、2 場面） ----------
def read_rle3(path):
    """RLE3 を読んで、生きたセルの (x, y, z) の配列を返す"""
    lines = open(path, encoding="utf-8").read().splitlines()
    body = "".join(l for l in lines if not l.startswith(("3D", "x=", "#"))).strip()
    cells, x, y, z, n = [], 0, 0, 0, ""
    for ch in body:
        if ch.isdigit():
            n += ch
            continue
        k, n = (int(n) if n else 1), ""
        if ch == "b":
            x += k
        elif ch == "o":
            cells += [(x + i, y, z) for i in range(k)]
            x += k
        elif ch == "$":
            y, x = y + k, 0
        elif ch == "/":
            z, y, x = z + k, 0, 0
        elif ch == "!":
            break
    return np.array(cells)


GUNS2 = [
    ("gun_3-6-5_p288_core.rle3", None, "銃 1：212セル（2026年12月12日）",
     ["48世代ごとに、左右へ1隻ずつ宇宙船を出します。", "同じ仕組みの銃が、ランダムな種から270回以上現れました。"],
     "まわりの小さな静物（4セル）が触媒として働きます"),
    ("gun_36_5_p96_c34_1.rle3", (2, 1, 0), "銃 2：128セル（2026年12月13日）",
     ["銃 1 とは別の仕組みで、48世代ごとに左右へ宇宙船を出します。", "128セルのどれか1つを消すだけで、銃として働かなくなります。"],
     "表示は軸を入れ替え、宇宙船が左右へ出る向きにそろえています"),
]


def make_guns2(out):
    S, B = parse("3,6/5")
    gps, run_gens, t_in, t_out = 8, 136, 1.5, 1.5
    L, Wd = 120, 40
    yaw, pitch = math.radians(-62), math.radians(20)
    per = t_in + run_gens / gps + t_out
    total = per * len(GUNS2)
    frames, t, idx = [], 0.0, 0
    for k, (fname, perm, heading, desc, note) in enumerate(GUNS2):
        cells = read_rle3(os.path.join(HERE, "runs", fname))
        if perm:
            cells = cells[:, list(perm)]
        c0 = center_of(cells)
        base = frame_base("3D Life（Carter Bays のルール）", f"{k + 1:02d} / {len(GUNS2):02d}   3D GLIDER GUN",
                          heading, desc, rule_text("3,6/5"),
                          [f"表示は中心の {Wd} × {Wd} × {L} セル  /  1世代 = {1 / gps:g}秒",
                           note + "。計算は端のない空間"])
        text(base, "パターンを拡大", (944, 568), 24, DIM)
        zr1, zr2 = (962, 618, 228, 228), (1380, 618, 228, 228)
        zoom_box(base, zr1, "銃の本体：48世代ごと")
        zoom_box(base, zr2, "出ていく宇宙船：周期20")
        lo = c0 - np.array([Wd / 2, Wd / 2, L / 2])
        big = View((70, 168, 800, 802), c0, 5.9, yaw, pitch)
        plan = [("setting", 0, t_in)] + [("running", g, 1 / gps) for g in range(1, run_gens + 1)] + [("setting", run_gens, t_out)]
        gen, cur, ship_last = 0, cells, None
        for i, (status, g, dur) in enumerate(plan):
            while gen < g:
                cur = step(cur, S, B)
                gen += 1
            s = base.copy()
            inside = np.all((cur >= lo) & (cur < lo + [Wd, Wd, L]), 1)
            big.box(s, lo, lo + [Wd, Wd, L])
            big.cubes(s, cur[inside])
            core = cur[np.abs(cur[:, 2] + 0.5 - c0[2]) <= 16]
            zv = View((0, 0, zr1[2], zr1[3]), c0, 5.6, yaw, pitch)
            zv.cubes(s.subsurface(zr1), core)
            far = cur[cur[:, 2] + 0.5 - c0[2] > 26]
            if len(far):  # 一番手前（中心に近い）の宇宙船
                ship_last = far[far[:, 2] <= far[:, 2].min() + 12]
            if ship_last is not None:
                sv = View((0, 0, zr2[2], zr2[3]), center_of(ship_last), 9, yaw, pitch)
                sv.cubes(s.subsurface(zr2), ship_last)
            pill = "初期配置" if i == 0 else ("停止して観察" if i == len(plan) - 1 else f"実行中  /  {gps}世代毎秒")
            frame_dynamic(s, g, len(cur), pill, (t + dur) / total, status)
            t += dur
            name = f"f{idx:04d}.png"
            idx += 1
            pygame.image.save(s, os.path.join(out, name))
            frames.append({"file": name, "dur": dur})
    return frames


def main():
    kind, out = sys.argv[1], sys.argv[2]
    os.makedirs(out, exist_ok=True)
    pygame.init()
    frames = {"ship": make_ship, "gun": make_gun, "ships4": make_ships4, "guns2": make_guns2}[kind](out)
    json.dump(frames, open(os.path.join(out, "frames.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=0)
    print(kind, len(frames), "コマ", round(sum(f["dur"] for f in frames), 2), "秒")


if __name__ == "__main__":
    main()
