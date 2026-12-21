"""宇宙船：S1-57-6-p14（ルール 3D5,7/6）

周期 14・速さ 2c/7・新しい

このファイルだけで形を持っているので、そのまま実行すれば動く（動かす部分は viewer/view_found.py）。
  python viewer/found/ship_S1-57-6-p14.py
元のファイル：search/ships/S1-57-6-p14.rle3
操作：Space 停止・再開、→ 1 世代（停止中）、R 最初から、+/- 速さ、ドラッグか矢印で回す、ホイールで拡大、F 宇宙船を追う、Esc 終わる。
（viewer/make_found.py が作ったファイル）
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import view_found

NAME = 'S1-57-6-p14'
KIND = 'ship'
NOTE = '周期 14・速さ 2c/7・新しい'
PATTERN = """\
3D version=1 size=32 pos=13,13,13
x=2 y=6 z=5 rule=3D5,7/6
$2o/2o$2o$2o/2o$2o$2o$2o$2o$2o/2$2o3$2o/3$2o$2o$2o!
"""

if __name__ == "__main__":
    view_found.play(NAME, KIND, NOTE, PATTERN)
