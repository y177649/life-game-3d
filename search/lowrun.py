"""優先度を下げて Python のプログラムを動かす（子の処理にも引き継がれる）。usage: python lowrun.py 記録ファイル プログラム [引数…]"""
import subprocess
import sys

with open(sys.argv[1], "w", encoding="utf-8") as f:
    sys.exit(subprocess.call([sys.executable, "-u", "-X", "utf8", *sys.argv[2:]], stdout=f, stderr=subprocess.STDOUT, creationflags=subprocess.BELOW_NORMAL_PRIORITY_CLASS))
