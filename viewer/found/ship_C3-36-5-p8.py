"""宇宙船：C3-36-5-p8（ルール 3D3,6/5）

周期 8・速さ 3c/4

このファイルだけで形を持っているので、そのまま実行すれば動く（動かす部分は viewer/view_found.py）。
  python viewer/found/ship_C3-36-5-p8.py
元のファイル：search/ships/C3-36-5-p8.rle3
操作：Space 停止・再開、→ 1 世代（停止中）、R 最初から、+/- 速さ、ドラッグか矢印で回す、ホイールで拡大、F 宇宙船を追う、Esc 終わる。
（viewer/make_found.py が作ったファイル）
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import view_found

NAME = 'C3-36-5-p8'
KIND = 'ship'
NOTE = '周期 8・速さ 3c/4'
PATTERN = """\
3D version=1 size=32 pos=13,13,13
x=6 y=6 z=4 rule=3D3,6/5
$bo2bo3$bo2bo/b4o$2o2b2o$o4bo$o4bo$2o2b2o$b4o/bo2bo$o4bo3$o4bo$bo2bo/2b2o$b4o$2o2b2o$2o2b2o$b4o$2b2o!
"""

if __name__ == "__main__":
    view_found.play(NAME, KIND, NOTE, PATTERN)
