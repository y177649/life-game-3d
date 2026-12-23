"""学術風の 1+1 の動画（logic36_film.py）の曲。既存の曲や録音は使わず、音も旋律も、このプログラムで作る。
ト長調、1 小節 2 秒（4 拍）、88 小節。ピアノの分散和音と、はじく弦が軽く動き、やわらかい弦の和音が支える。場面が変わる小節で、楽器の数を変える。
usage: python -X utf8 logic36_film_music.py 出力.wav"""
import sys
import wave

import numpy as np
from scipy.signal import butter, fftconvolve, sosfilt

SR = 44100; BAR = 2.; NM = {"C": 0, "D": 2, "E": 4, "F": 5, "G": 7, "A": 9, "B": 11}; rng = np.random.default_rng(36)
#      和音：低音と、上の 4 つの音
CH = {"G": "G2 B3 D4 G4 B4", "D": "D3 A3 D4 F#4 A4", "D/F#": "F#2 A3 D4 F#4 A4", "Em": "E3 B3 E4 G4 B4", "Bm": "B2 B3 D4 F#4 B4", "C": "C3 G3 C4 E4 G4", "G/B": "B2 B3 D4 G4 B4", "Am7": "A2 A3 C4 E4 G4", "Dsus": "D3 A3 D4 G4 A4"}
#      場面、和音（1 小節に 1 つ）、強さ、旋律（小節は | で区切る。「音 長さ（秒）」。- は休み）
A = "B5 .5 D6 .25 B5 .25 G5 1|A5 .5 B5 .25 A5 .25 F#5 1|G5 .5 A5 .25 B5 .25 E5 1|F#5 .5 G5 .25 F#5 .25 D5 1|E5 .5 G5 .5 C6 .5 B5 .5|D6 .5 B5 .5 G5 1|A5 .5 C6 .25 B5 .25 A5 .5 G5 .5|A5 1 F#5 .5 D5 .5"
B = "G5 .5 E5 .5 C6 1|A5 .5 F#5 .5 D6 1|D6 .5 B5 .5 F#5 1|G5 .5 B5 .5 E6 1|C6 .5 B5 .25 A5 .25 E5 1|F#5 .5 A5 .5 D6 1|B5 .5 A5 .25 B5 .25 G5 1|G5 2"
SEQ = [("title", "G Em C D", .55, "- 1 D5 .25 G5 .25 B5 .5|G5 .5 B5 .5 E6 1|E6 .5 D6 .25 C6 .25 G5 1|A5 1 F#5 .5 D5 .5"),
       ("rule", "G C G D Em C G/B C Dsus D", .42, "D5 2|E5 2|G5 1 B5 1|A5 2|G5 1 B5 1|C6 1 G5 1|B5 1 D6 1|C6 1 E5 1|G5 1 A5 1|F#5 2"),
       ("gun", "G D/F# Em Bm C G/B Am7 D", .62, A), ("all", "C D Bm Em Am7 D G G", .72, B), ("run1", "G D/F# Em Bm C G/B Am7 D", .62, A),
       ("minus", "C G/B Am7 D G D", .56, "E5 .5 G5 .5 C6 1|B5 .5 D6 .5 G5 1|A5 .5 G5 .25 A5 .25 C6 1|A5 1 F#5 1|G5 .5 B5 .5 D6 1|A5 2"),
       ("run2", "C D Em D", .66, "G5 .5 C6 .5 E6 1|F#5 .5 A5 .5 D6 1|G5 .5 B5 .5 E6 1|D6 .5 A5 .5 F#5 1"),
       ("plus", "G D/F# Em D C G/B Am7 D C D Em D", .72, "G5 .5 A5 .25 B5 .25 D6 1|A5 .5 B5 .25 A5 .25 F#5 1|G5 .5 A5 .25 B5 .25 E6 1|D6 .5 A5 .5 F#5 1|G5 .5 C6 .5 E6 1|D6 .5 B5 .5 G5 1|C6 .5 B5 .25 A5 .25 E5 1|F#5 .5 A5 .5 D6 1|E6 .5 D6 .25 C6 .25 G5 1|F#5 .5 A5 .5 D6 1|E6 .5 B5 .5 G5 1|A5 .5 B5 .25 C6 .25 D6 1"),
       ("run3", "Em C G D C D", .60, "G5 .5 B5 .5 E6 1|C6 .5 G5 .5 E5 1|D5 .5 G5 .5 B5 1|A5 2|E5 .5 G5 .5 C6 1|D6 .5 C6 .25 B5 .25 A5 1"),
       ("halt", "G C G/B C D G", .86, "B5 .5 D6 .5 G6 1|E6 .5 D6 .25 C6 .25 G5 1|D6 .5 B5 .5 G5 1|C6 .5 E6 .5 G6 1|F#6 .5 E6 .25 D6 .25 A5 1|G5 .5 B5 .5 D6 1"),
       ("result", "G D/F# Em C G/B C D G", .78, "B5 .5 D6 .25 B5 .25 G5 1|A5 .5 B5 .25 A5 .25 F#5 1|G5 .5 B5 .5 E6 1|E6 .5 D6 .25 C6 .25 G5 1|D6 .5 B5 .5 G5 1|C6 .5 E6 .5 G6 1|F#6 .5 E6 .25 D6 .25 A5 1|G5 2"),
       ("notes", "C G/B Am7 D C D G G", .50, "E5 .5 G5 .5 C6 1|B5 1 G5 1|A5 .5 G5 .25 A5 .25 C6 1|A5 1 F#5 1|G5 .5 E5 .5 C6 1|A5 1 F#5 1|G5 .5 B5 .5 D6 1|G6 2")]
CS = [(n, c, y) for n, q, y, _ in SEQ for c in q.split()]; ML = [b for _, _, _, m in SEQ for b in m.split("|")]; NB = len(CS); assert NB == len(ML) == 88


def hz(n):
    return 440 * 2 ** ((NM[n[0]] + n.count("#") - n[1:].count("b") + 12 * (int(n[-1]) + 1) - 69) / 12)


CACHE = {}


def pad(f, kind, bright):
    """大勢で弾く音：倍音のまわりに幅を持たせたスペクトルから、くり返せる 6 秒の音を作る（左右は別の位相）"""
    key = (round(f, 3), kind, round(bright, 1))
    if key not in CACHE:
        N = 1 << 18; fr = np.fft.rfftfreq(N, 1 / SR); s = np.zeros(len(fr))
        for k in range(1, int(9000 / f) + 1):
            c = k * f
            a = {"弦": lambda: k ** -1.05 / (1 + (c / (900 + 3200 * bright)) ** 3), "金管": lambda: k ** -.35 / (1 + (c / (420 + 1500 * bright)) ** 4),
                 "声": lambda: k ** -.9 * (.12 + np.exp(-((c - 620) / 170) ** 2) + .55 * np.exp(-((c - 1050) / 200) ** 2) + .2 * np.exp(-((c - 2700) / 350) ** 2) + (.8 if k == 1 else 0))}[kind]()
            w = {"弦": .011, "金管": .0032, "声": .013}[kind] * c ** .95 + .25; i, j = np.searchsorted(fr, [c - 5 * w, c + 5 * w]); s[i:j] += a / w ** .5 * np.exp(-((fr[i:j] - c) / w) ** 2)
        x = np.stack([np.fft.irfft(s * np.exp(2j * np.pi * rng.random(len(fr))), N) for _ in "LR"]); CACHE[key] = (x / np.sqrt((x ** 2).mean())).astype(np.float32)
    return CACHE[key]


def put(out, x, t, g):
    i = max(0, int(t * SR)); n = min(x.shape[-1], out.shape[1] - i)
    if n > 0:
        out[:, i:i + n] += x[..., :n] * g


def note(out, kind, n, t, d, g, bright, att, rel, pan=0.):
    x = pad(hz(n), kind, bright); L = int((d + rel) * SR); o = rng.integers(x.shape[1]); x = x[:, (o + np.arange(L)) % x.shape[1]]; u = np.arange(L) / SR
    e = np.sin(np.pi / 2 * np.minimum(1, u / att)) ** 2 * np.where(u < d, 1, np.cos(np.pi / 2 * np.clip((u - d) / rel, 0, 1)) ** 2); put(out, x * e * np.array([[1 - pan], [1 + pan]]), t, g)


def piano(out, n, t, g, pan=0., d=1.):
    """たたく弦：1 音に 3 本の弦（少しずつ高さが違う）。高い倍音ほど早く消え、はじめに短い打つ音"""
    f = hz(n); u = np.arange(int(3.5 * SR)) / SR; x = np.zeros(len(u)); r = .55 + (f / 330) ** .5 * .5
    for k in range(1, min(14, int(9000 / f)) + 1):
        w = f * k * np.sqrt(1 + 3.5e-4 * k * k); a = k ** -1.25 * abs(np.sin(np.pi * k / 7.3)) / (1 + (w / 3800) ** 2)
        x += a * sum(np.sin(2 * np.pi * w * c * u + p) for c, p in ((.99965, 0), (1, .4), (1.0004, 1.1))) / 3 * (.75 * np.exp(-u * r * (1.6 + .5 * k)) + .25 * np.exp(-u * r * (.5 + .12 * k)))
    x += sosfilt(butter(2, [300, 2500], "band", fs=SR, output="sos"), rng.normal(size=len(u))) * np.exp(-u * 130) * .05; x *= np.minimum(1, u / .003) * np.exp(-np.maximum(0, u - d) * 5); put(out, x[None] * np.array([[1 - pan], [1 + pan]]), t, g)


def pizz(out, n, t, g, pan=0.):
    f = hz(n); u = np.arange(int(1.2 * SR)) / SR; x = sum(k ** -1.3 * np.sin(2 * np.pi * f * k * u) * np.exp(-u * (5 + 3.2 * k) * (f / 200) ** .35) for k in range(1, 9)) * np.minimum(1, u / .002); put(out, x[None] * np.array([[1 - pan], [1 + pan]]), t, g)


def bell(out, n, t, g, pan=0.):
    """チェレスタ風のやわらかい鐘"""
    f = hz(n); u = np.arange(int(2.2 * SR)) / SR; x = sum(a * np.sin(2 * np.pi * f * r * u) * np.exp(-u * d) for r, a, d in ((1, 1, 2.2), (4.0, .16, 7), (6.9, .05, 14))) * np.minimum(1, u / .004); put(out, x[None] * np.array([[1 - pan], [1 + pan]]), t, g)


def main(p):
    N = int((NB * BAR + 5) * SR); out = np.zeros((2, N), np.float32); dry = np.zeros_like(out); up = lambda n, k: n[:-1] + str(int(n[-1]) + k); h = lambda: rng.normal() * .005; past = None
    for b, ((sc, c, y), m) in enumerate(zip(CS, ML)):
        t = b * BAR; ns = CH[c].split(); bass, top = ns[0], ns[1:]; new = sc != past; past = sc; last = b >= NB - 2
        for i, n in enumerate(ns):                                          # やわらかい弦
            note(out, "弦", n, t - .12, BAR + (1.5 if b == NB - 1 else 0), .030 * y * (1.3 if i == 0 else 1), .25 + .5 * y, .45, .7, (0, .3, -.25, .2, -.35)[i])
        if y > .7:                                                          # にぎやかな場面だけ、1 オクターブ上の弦
            note(out, "弦", up(top[2], 1), t - .1, BAR, .018 * y, .6, .5, .7, .2)
        for k in range(1 if b == NB - 1 else 8):                            # 羽ばたくような分散和音
            q = [0, 2, 1, 3, 2, 3, 1, 2][k]; piano(dry, up(top[q], 0 if k % 4 else 0), t + k * .25 + h(), (.050 if k else .062) * (.5 + .6 * y), (-.25, .1, -.1, .3)[q], .9)
        piano(dry, bass, t + h(), .085 * (.45 + .6 * y), -.15, 1.9)
        if sc not in ("title", "rule") and not last:                        # はじく弦：低音と、裏の拍の和音
            pizz(dry, bass, t, .16 * y, -.1); pizz(dry, up(top[1], -1), t + 1, .11 * y, -.1); [pizz(dry, n, t + o + h(), .055 * y, .3) for o in (.5, 1.5) for n in top[1:3]]
        u = t; w = m.split()
        for n, d in zip(w[::2], map(float, w[1::2])):
            if n != "-":
                piano(dry, n, u + h(), .080 * (.55 + .5 * y), .12, d + .5)
                if sc in ("title", "all", "plus", "halt", "result"):
                    bell(out, n, u, .022 * y, .3)
                if y >= .7:
                    note(out, "弦", n, u - .04, d, .040 * y, .7, .12, .35, -.15)
            u += d
        if new and b:                                                       # 場面の変わり目：小さくかけ上がる音
            for k, n in enumerate(("D6", "G6", "B6", "D7") if c[0] == "G" else (up(top[1], 2), up(top[2], 2), up(top[3], 2))):
                bell(out, n, t + k * .07, .016 * (.5 + y), .3 - .15 * k)
    u = np.arange(int(2.6 * SR)) / SR; ir = rng.normal(size=(2, len(u))) * np.exp(-u * 6.9 / 2.1); lo = sosfilt(butter(1, 4200, fs=SR, output="sos"), ir); ir = lo * np.minimum(1, u / .012); ir /= np.sqrt((ir ** 2).sum(1, keepdims=True))      # 小さめのホールの響き
    x = out + dry; wet = np.stack([fftconvolve(x[i], ir[i])[:N] for i in (0, 1)]); y = x * .85 + wet * .32; y = sosfilt(butter(2, 32, "high", fs=SR, output="sos"), y); T = np.arange(N) / SR
    y *= np.clip(T / .15, 0, 1) * np.clip((NB * BAR - T) / 3, 0, 1); y /= np.percentile(np.abs(y), 99.9) / .72; y = np.tanh(y * 1.05) * .9; y = y[:, :int(NB * BAR * SR)]
    print("場面ごとの音の大きさ（dB）", {n: round(20 * np.log10(np.sqrt((y[:, int(i * BAR * SR):int((i + 4) * BAR * SR)] ** 2).mean()))) for i, (n, _, _) in enumerate(CS) if not i or CS[i - 1][0] != n}, "最大", float(np.abs(y).max()))
    w = wave.open(p, "wb"); w.setnchannels(2); w.setsampwidth(2); w.setframerate(SR); w.writeframes((y.T * 32767).astype(np.int16).tobytes()); w.close()


if __name__ == "__main__":
    main(sys.argv[1])
