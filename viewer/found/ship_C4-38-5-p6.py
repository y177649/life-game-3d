"""宇宙船：C4-38-5-p6（ルール 3D3,8/5）

周期 6・速さ c/2

このファイルだけで形を持っているので、そのまま実行すれば動く（動かす部分は viewer/view_found.py）。
  python viewer/found/ship_C4-38-5-p6.py
元のファイル：search/ships/C4-38-5-p6.rle3
操作：Space 停止・再開、→ 1 世代（停止中）、R 最初から、+/- 速さ、ドラッグか矢印で回す、ホイールで拡大、F 宇宙船を追う、Esc 終わる。
（viewer/make_found.py が作ったファイル）
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import view_found

NAME = 'C4-38-5-p6'
KIND = 'ship'
NOTE = '周期 6・速さ c/2'
PATTERN = """\
3D version=1 size=32 pos=13,13,13
x=4 y=6 z=6 rule=3D3,8/5
3$o2bo/2$o2bo/$o2bo2$o2bo$b2o$4o/o2bo2$o2bo2$b2o$b2o/2$b2o$b2o/2$4o$b2o!
"""

if __name__ == "__main__":
    view_found.play(NAME, KIND, NOTE, PATTERN)
