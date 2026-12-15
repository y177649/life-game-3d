"""探索の一時停止。

一時停止ファイル（既定は %TEMP%/gun/PAUSE、環境変数 GUN_PAUSE_FILE で変えられる）がある間、
探索プログラムは次の区切りで止まって待つ。bench.py が GPU をあけて効率を正しく測るために使う。
環境変数 GUN_NOPAUSE=1 のプロセス（bench.py が動かす測定用のもの）は止まらない。
"""
import os
import time


def path():
    return os.environ.get("GUN_PAUSE_FILE") or os.path.join(os.environ.get("TEMP", "/tmp"), "gun", "PAUSE")


def paused():
    return not os.environ.get("GUN_NOPAUSE") and os.path.exists(path())


def wait(say=None):
    """一時停止ファイルがある間は待つ。返り値: 止まっていた秒数（止まらなければ 0）"""
    if not paused():
        return 0.0
    t0 = time.time()
    if say:
        say(f"一時停止（{path()} がある間）")
    while paused():
        time.sleep(1)
    dt = time.time() - t0
    if say:
        say(f"再開（{dt:.0f} 秒止まっていた）")
    return dt
