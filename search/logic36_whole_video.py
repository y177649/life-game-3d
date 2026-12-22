"""3,6/5：1+1 の機械を丸ごと動かした記録（logic36_whole_record.py の出力）を動画にする（ffmpeg が要る）。
usage: python -X utf8 logic36_whole_video.py 置き方 記録.npz 出力.mp4 [静止画だけの番号,…]"""
import subprocess
import sys

import numpy as np
from PIL import Image, ImageDraw

import logic36_r110 as R
from logic36_circuit import V
from logic36_independent import read, run
from logic36_layout_proof import check
from logic36_logic import read_layout
from logic36_video import BG, H, SS, W, card, draw, font
from logic36_whole import cull_table

COL = {"論理の列": (74, 176, 255), "中継の列": (112, 124, 156), "カウンターへの列": (255, 150, 60), "始まりの合図": (255, 92, 138)}; BLOCK = np.array([[0, 0, 1], [1, 0, 1], [0, 1, 0], [1, 1, 0]]); Y = (255, 214, 64); INK = (240, 244, 255); SUB = (176, 188, 214)


def kind(n):
    return "始まりの合図" if n == "START" else "カウンターへの列" if "." in n else "中継の列" if n[0] == "r" else "論理の列"


class Scene:
    def __init__(self, D, base):
        self.D, self.base = D, base; K = list(COL); self.col = np.array([COL[k] for k in K] + [(150, 158, 178)], np.uint8); self.T = [(R.ax(d), np.delete(np.asarray(q), R.ax(d)), K.index(kind(n))) for n, (d, t, q) in D["L"].items()]
        self.T.sort(key=lambda x: x[2] != 1)                                # 中継を先に塗り、ほかで上書きする
        az, el = .62, .5; ca, sa, ce, se = np.cos(az), np.sin(az), np.cos(el), np.sin(el); self.right, self.up = np.array([-sa, ca, 0]), np.array([-se * ca, -se * sa, ce])

    def fit(self, p):
        x, y = p @ self.right, p @ self.up; self.sc = min(870 / (x.max() - x.min()), 550 / (y.max() - y.min())) * SS; self.c = ((x.max() + x.min()) / 2, (y.max() + y.min()) / 2)

    def pr(self, p):
        p = np.asarray(p, float); return np.stack([(p @ self.right - self.c[0]) * self.sc + 460 * SS, 400 * SS - (p @ self.up - self.c[1]) * self.sc], -1)

    def cls(self, p):
        k = np.full(len(p), 4)
        for a, q, i in self.T:
            u = np.delete(p, a, 1) - q; k[((u >= -3) & (u <= 9)).all(1)] = i
        return k

    def tidy(self, p):
        """最後の衝突を過ぎて、もう何ともぶつからない宇宙船を描かない。計算では 400 世代ごとにまとめて取り除くので、そのまま描くと、線の先が伸び縮みして見える"""
        k = np.zeros(len(p), bool)
        for a, u, v, s, *q, lo, hi in self.cut:
            x = (p[:, a] - q[a]) * s; k |= (p[:, u] >= q[u] - 2) & (p[:, u] <= q[u] + 9) & (p[:, v] >= q[v] - 2) & (p[:, v] <= q[v] + 9) & ((x < lo) | (x > hi + 8))
        return p[~k]

    def frame(self, p, g, num, halt, now):
        p = self.tidy(p); a = np.full((H * SS, W * SS, 3), BG, np.uint8); q = self.pr(p).round().astype(int); k = self.cls(p); o = np.argsort(k != 1, kind="stable")
        for i in o:
            x, y = q[i]; r = 2 if k[i] in (1, 4) else 3
            if 0 < x < 930 * SS and 100 * SS < y < 680 * SS:
                a[y:y + r, x:x + r] = self.col[k[i]]
        im = Image.fromarray(a); d = ImageDraw.Draw(im); t = lambda x, y, s, f, c=INK, m="lm": d.text((x * SS, y * SS), s, font=font(f), fill=c, anchor=m)
        t(40, 40, "1 + 1 を計算する機械の全体", 30); t(40, 80, f"線はどれも、たくさんの宇宙船が並んで飛んでいる行列。第 {g:,} 世代", 18, SUB); t(40, 112, now, 21, Y)
        for j, b in enumerate(self.base):
            x, y = self.pr(b); d.ellipse([x - 9 * SS, y - 9 * SS, x + 9 * SS, y + 9 * SS], outline=Y, width=2 * SS); d.text((x + 14 * SS, y), "AB"[j], font=font(22), fill=Y, anchor="lm")
        for j, n in enumerate(num):                                         # 右側：2 つの数
            x = 1000 + 140 * j; t(x + 40, 170, "AB"[j], 30, INK, "mm"); t(x + 40, 250, str(n), 76, Y, "mm")
            for v in range(4):
                y = 500 - 50 * v; d.line([(x + 10) * SS, y * SS, (x + 70) * SS, y * SS], fill=(70, 82, 116), width=SS); t(x - 2, y, str(v), 16, SUB, "rm")
                if v == n:
                    d.rectangle([(x + 26) * SS, (y - 12) * SS, (x + 54) * SS, y * SS], fill=Y)
        t(1110, 560, "止まった" if halt else "計算中", 24, (120, 230, 150) if halt else SUB, "mm"); x = 40
        for n, c in COL.items():
            d.rectangle([x * SS, 692 * SS, (x + 14) * SS, 706 * SS], fill=c); t(x + 22, 699, n, 16, SUB); x += 44 + 17 * len(n)
        return im.resize((W, H), Image.LANCZOS)


def gun_scene():
    """線の正体：銃が宇宙船を撃つようす"""
    c = read("runs/gun_3-6-5_p48_min58.rle3"); a = int(np.argmax(np.ptp(run(c, 480), axis=0))); c = np.roll(c, 1 - a, axis=1); m = c.mean(0); c = run(c, 480); a = 1; d = np.eye(3)[a]      # 撃つ向きを、画面の横（y 軸）にそろえる
    for i in range(240):
        w = c[(np.abs(c - m)[:, a] < 175) & ((c - m)[:, a] > -8)]; far = (w - m)[:, a] > 14
        yield w, [COL["論理の列"] if f else (150, 158, 178) for f in far], (m + 68 * d, .3, .3, 6.6), "線の正体は、宇宙船の行列", "左の灰色が「銃」。48 世代ごとに宇宙船を 1 隻撃つ。遠くから見ると、この行列が 1 本の線に見える", [], (), ()
        c = run(c, 1); c = c[np.abs(c - m)[:, a] < 260]


def near(C, r, g, num, title, sub):
    c = C[(C[:, 0] == g) & (C[:, 1] == r)][:, 2:]; c = c[c[:, 2] > -42]; still = np.zeros(len(c), bool)
    for v in range(4):
        m = np.isin(c @ [1, 100, 10000], (BLOCK + [0, 0, 15 * v]) @ [1, 100, 10000]) & (np.abs(c[:, :2]) < 2).all(1); w = (np.abs(c[:, :2]) <= 4).all(1) & (np.abs(c[:, 2] - 15 * v) <= 4)
        still |= m if m.sum() == 4 and w.sum() == 4 else False              # まわりにほかのセルがないときだけ、静物として塗る
    gd, lab = [], []; right = np.array([-np.sin(.4), np.cos(.4), 0])
    for v in range(4):
        p = np.array([1, 1, 15 * v + .5]); gd.append((p - right * 7, p + right * 7, (110, 122, 156))); lab.append((p + right * 9, str(v), (130, 142, 176)))
    return draw(c, [Y if s else (255, 128, 72) for s in still], (np.array([1., 1., 17.]), .4, .16, 8.4), title, sub + f"　　第 {g:,} 世代", [], gd, lab)


def main(path, rec, out, only=None):
    D = read_layout(path); z = np.load(rec); F, C, N, base = z["frames"], z["close"], z["counts"], z["base"]; S = Scene(D, base); R.init("runs/logic36_parts"); g_ = check("runs/logic36_parts", D)[2]; ev = {n: [] for n in D["L"]}
    for a, ka, c, kb, m in D["kill"]:
        ev[a].append(ka); ev[c].append(kb)
    S.cut = cull_table("runs/logic36_parts", D, g_, ev)[0]; G = np.unique(F[:, 0]); p = F[F[:, 0] == G[0]][:, 1:]; S.fit(p[S.cls(p) != 3].astype(float)); num = lambda g: N[N[:, 0] <= g][-1][1:].tolist(); i = 0; cut = {}
    for a, b in zip(N[:-1], N[1:]):                                         # 数が変わる場面だけ、近くで見る
        r = int(np.flatnonzero(a[1:] != b[1:])[0]); cut[int(b[0])] = (r, f"{'AB'[r]} を {'＋1' if b[r + 1] > a[r + 1] else '−1'} する", "下から来た宇宙船が、黄色い静物に順に当たり、1 目盛り" + ("上げる" if b[r + 1] > a[r + 1] else "下げる") + "")

    n, l = next((n, l) for n, l in D["L"].items() if n[0] == "Z"); a = R.ax(l[0]); s = l[0][a]; end = 15 * max([kb for _, _, b, kb, _ in D["kill"] if b == n])      # 止まった合図：Z の列の、最後に消される場所より先を通る宇宙船
    u = F[:, 1:] - np.asarray(l[2]); v = np.delete(u, a, 1); m = ((v >= -3) & (v <= 9)).all(1) & (u[:, a] * s > end + 20); stop = int(F[m][:, 0].min()) if m.any() else 10**9; print("数", N.tolist(), "止まった合図", stop)

    def frames():
        yield lambda: card("3次元ライフゲームで 1 + 1", "規則 3,6/5。約 179 万個のセルから始めて、機械の全体を 1 世代ずつ計算した記録です\n次に何をするかも、機械の中の宇宙船だけで決まります"), 100
        for x in gun_scene():
            yield (lambda x=x: draw(*x)), 1
        yield lambda: card("機械の全体を見る", "青：次に何をするかを決める宇宙船の列　　灰色：信号を運ぶ中継の宇宙船の列\nオレンジ：カウンターへ向かう宇宙船の列　　ピンク：始まりの合図\n\n止まっているブロックは、黄色い丸の中の 4 セルだけ。その高さが数を表します"), 170
        last = 0; ks = sorted(cut); say = lambda g: "いま：A が 0 かどうかを調べる → 0 ではないので、A を −1 する" if g < ks[0] else "いま：B を ＋1 する" if g < ks[1] else "いま：もう一度、A が 0 かどうかを調べる" if g < stop else "A が 0 だったので、止まった合図が出た"
        for g in G.tolist():
            for x in [x for x in cut if last < x <= g]:
                r, ti, su = cut[x]; dn = "−" in ti; m = C[(C[:, 1] == r) & (C[:, 0] <= x - (100 if dn else 0)) & (C[:, 0] > x - (720 if dn else 3680))]; k, was = 0, False
                for y in np.unique(m[:, 0]).tolist():                       # k：下から入ってきた宇宙船の数
                    c = m[m[:, 0] == y][:, 2:]; on = bool(((c[:, 2] < -25) & (np.abs(c[:, :2] - 1) < 14).all(1)).any()); k += on and not was; was = on
                    yield (lambda y=y, k=k: near(C, r, y, num(y), ti, f"{su}　{k} / {2 if dn else 22} 隻目")), 3 if dn or k < 3 else 1
            last = g; yield (lambda g=g: S.frame(F[F[:, 0] == g][:, 1:], g, num(g), g >= stop, say(g))), 1
        yield (lambda: S.frame(F[F[:, 0] == G[-1]][:, 1:], int(G[-1]), num(G[-1]), True, say(G[-1]))), 72
        yield lambda: card("答え：1 + 1 = 2", "この機械は、短く計算するための専用の配線です\n証明は、人による確認をまだ受けていません"), 120
    if only is None:
        ff = subprocess.Popen(["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}", "-r", "24", "-i", "-", "-c:v", "libx264", "-crf", "20", "-pix_fmt", "yuv420p", "-movflags", "+faststart", out], stdin=subprocess.PIPE)
    for f, k in frames():
        if only is None:
            b = f().tobytes(); [ff.stdin.write(b) for _ in range(k)]
        elif i in only:
            f().save(out.replace(".mp4", f"_{i}.png"))
        i += 1
    if only is None:
        ff.stdin.close(); ff.wait()
    print("コマ", i)


if __name__ == "__main__":
    main(*sys.argv[1:4], [int(x) for x in sys.argv[4].split(",")] if len(sys.argv) > 4 else None)
