"""宇宙船：S4-57-6-p8（ルール 3D5,7/6）

周期 8・速さ c/2・新しい

このファイルだけで形を持っているので、そのまま実行すれば動く（動かす部分は viewer/view_found.py）。
  python viewer/found/ship_S4-57-6-p8.py
元のファイル：search/ships/S4-57-6-p8.rle3
操作：Space 停止・再開、→ 1 世代（停止中）、R 最初から、+/- 速さ、ドラッグか矢印で回す、ホイールで拡大、F 宇宙船を追う、Esc 終わる。
（viewer/make_found.py が作ったファイル）
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import view_found

NAME = 'S4-57-6-p8'
KIND = 'ship'
NOTE = '周期 8・速さ c/2・新しい'
PATTERN = """\
3D version=1 size=32 pos=12,12,12
x=8 y=2 z=3 rule=3D5,7/6
8o$2b4o/2ob2ob2o$3b2o/3o2b3o$3o2b3o!
"""

if __name__ == "__main__":
    view_found.play(NAME, KIND, NOTE, PATTERN)
