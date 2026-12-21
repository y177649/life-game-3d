"""宇宙船：C5-78-5-p4（ルール 3D7,8/5）

周期 4・速さ c/2

このファイルだけで形を持っているので、そのまま実行すれば動く（動かす部分は viewer/view_found.py）。
  python viewer/found/ship_C5-78-5-p4.py
元のファイル：search/ships/C5-78-5-p4.rle3
操作：Space 停止・再開、→ 1 世代（停止中）、R 最初から、+/- 速さ、ドラッグか矢印で回す、ホイールで拡大、F 宇宙船を追う、Esc 終わる。
（viewer/make_found.py が作ったファイル）
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import view_found

NAME = 'C5-78-5-p4'
KIND = 'ship'
NOTE = '周期 4・速さ c/2'
PATTERN = """\
3D version=1 size=32 pos=14,14,14
x=4 y=3 z=4 rule=3D7,8/5
$b2o$b2o/b2o$b2o$4o/3bo/b2o!
"""

if __name__ == "__main__":
    view_found.play(NAME, KIND, NOTE, PATTERN)
