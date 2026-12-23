"""解説動画の続きの版（cont）と完全版（full）を、公開済みの 15 分の動画を使って作る。声・足す章の絵は作り直し、前半の画面はもとの動画から写す（計算の記録 data.pkl と立ち絵の素材がない所でも作れる）。
usage: EXPLAIN=full|cont EXPLAIN_FONTS=太いゴシック,見出しの字体 python -X utf8 explain_join.py DIR 出力.mp4 [静止画だけの行@進み具合,…]
DIR：part1.mp4（公開済みの動画）、orig/・full/・cont/（explain_sound.py の声と sound.wav。orig はもとの台本）、machine_*.pkl（explain_full.py）、sprites.pkl（もとの動画から取り出した立ち絵 {(人, 表情, 口, まばたき, ゆれ, 話しているか, 背景): RGBA}）。どれも git に入れない"""
import math
import os
import pickle
import subprocess
import sys
import threading
from multiprocessing import Pool

import numpy as np
from PIL import Image

import explain_full
import explain_script as S
import explain_sound as E
import explain_video as V

MODE = os.environ["EXPLAIN"]; ORIG = S.FULL[:-len(S.EXTRA) - 1] + S.FULL[-1:]; BOX = {"め": (0, 372), "ず": (1000, 372)}; CUR = {}; NEED = {"whole"}      # NEED：計算の記録が要る絵。もとの動画から写す


def sprite(q, pose, beat, talk, loud, blink, K={}):
    """explain_video.chara のかわり。取り出してある状態のうち、いちばん近いものを返す"""
    pose = pose if pose in V.POSES[q] else "ふつう"; m = 0 if not talk or loud < .03 else 1 if loud < .09 else 2; s = (q, pose, m, bool(blink), round(math.sin(math.pi * beat) * 5), talk, CUR["mode"])
    if s not in K:
        c = [(9 * (k[1] != s[1]) + 5 * abs(k[2] - s[2]) + 3 * (k[3] != s[3]) + abs(k[4] - s[4]) * .8 + 6 * (k[5] != s[5]) + 2.5 * (k[6] != s[6]) + (n < 3) * 1.5, k) for k, (a, n) in CUR["art"].items() if k[0] == q]; k = min(c, key=lambda x: x[0])[1]; im = Image.new("RGBA", (500, 500)); cx = 118 if q == "め" else 1158; im.paste(Image.fromarray(CUR["art"][k][0]), (BOX[q][0] - cx + 250, BOX[q][1] - 226)); K[s] = im
    return K[s]


def setup(o):
    CUR.update(art=pickle.load(open(f"{o}/sprites.pkl", "rb"))); V.chara = sprite; explain_full.load(o); T = E.timeline(f"{o}/{MODE}"); CUR.update(T=T, L=V.loudness(f"{o}/{MODE}", T)); return T


def one(k):
    T, L = CUR["T"], CUR["L"]; t = k / V.FPS; x = [x for x in T if x[0] <= t][-1]; CUR["mode"] = "card" if x[3] is None else "dark" if x[4][0] in V.SPACE else "paper"; return V.frame(T, t, L[min(k, len(L) - 1)]).tobytes()


def main(o, out, only=None):
    T = setup(o); n = int((T[-1][0] + T[-1][1] + 1) * V.FPS)
    if only:
        im = []
        for q in only.split(","):
            i, f = (q.split("@") + [".6"])[:2]; x = T[-1 - [y[3] for y in T][::-1].index(int(i))]; im.append(Image.frombytes("RGB", (V.W, V.H), one(int((x[0] + x[1] * float(f)) * V.FPS))))
        s = Image.new("RGB", (640 * 3, 360 * -(-len(im) // 3))); [s.paste(x.resize((640, 360), Image.LANCZOS), (640 * (i % 3), 360 * (i // 3))) for i, x in enumerate(im)]; s.save(out); return
    old = {}                                                                # 新しいコマ → もとの動画のコマ
    O = E.SCRIPT; E.SCRIPT = ORIG; TO = E.timeline(f"{o}/orig"); E.SCRIPT = O; key = lambda x: (x[5], x[6]); at = {key(x): x for x in TO}
    if MODE == "full":
        cut = next(i for i, x in enumerate(T) if x[3] is None and x[5] == S.EXTRA[0][0]); assert all(abs(a[0] - b[0]) < 1e-6 and a[3:] == b[3:] for a, b in zip(T[:cut], TO)); old = {k: k for k in range(math.ceil(T[cut][0] * V.FPS))}
        for k in range(n):
            x = [x for x in T if x[0] <= k / V.FPS][-1]
            if k not in old and x[3] is not None and x[4][0] in NEED:
                old[k] = round((at[key(x)][0] + k / V.FPS - x[0]) * V.FPS)
    keep = {v for k, v in old.items() if k != v}; new = [k for k in range(n) if k not in old]; print("コマ", n, "もとの動画から", len(old), "新しく描く", len(new), "長さ", round(n / V.FPS / 60, 2), "分", flush=True)
    ff = subprocess.Popen(["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{V.W}x{V.H}", "-r", str(V.FPS), "-i", "-", "-i", f"{o}/{MODE}/sound.wav", "-r", "24", "-c:v", "libx264", "-crf", "19", "-pix_fmt", "yuv420p", "-c:a", "aac", "-ar", "48000", "-ac", "2", "-b:a", "192k", "-shortest", "-movflags", "+faststart", out], stdin=subprocess.PIPE); store = {}; size = V.W * V.H * 3
    with Pool(int(os.environ.get("JOBS", 2))) as p:
        G = threading.Semaphore(400); feed = (G.acquire() and None or k for k in new); it = p.imap(one, feed); k = 0      # 先に描きすぎてメモリーを使い切らないよう、400 コマまで
        if old:
            d = subprocess.Popen(["ffmpeg", "-loglevel", "error", "-i", f"{o}/part1.mp4", "-vf", "select='not(mod(n\\,2))'", "-vsync", "0", "-f", "rawvideo", "-pix_fmt", "rgb24", "-"], stdout=subprocess.PIPE)
            for j in range(max(old.values()) + 1):
                b = d.stdout.read(size); assert len(b) == size, j
                if old.get(j) == j:
                    ff.stdin.write(b); k = j + 1
                if j in keep:
                    store[j] = b
            d.kill()
        for k in range(k, n):
            if k in old:
                ff.stdin.write(store[old[k]])
            else:
                ff.stdin.write(next(it)); G.release()
            if k % 600 == 0:
                print(k, "/", n, flush=True)
    ff.stdin.close(); print("★ 書いた", out, ff.wait(), flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:4])
