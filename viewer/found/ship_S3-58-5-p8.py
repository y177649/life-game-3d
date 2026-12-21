"""宇宙船：S3-58-5-p8（ルール 3D5,8/5）

周期 8・速さ c/2・新しい

このファイルだけで形を持っているので、そのまま実行すれば動く（動かす部分は viewer/view_found.py）。
  python viewer/found/ship_S3-58-5-p8.py
元のファイル：search/ships/S3-58-5-p8.rle3
操作：Space 停止・再開、→ 1 世代（停止中）、R 最初から、+/- 速さ、ドラッグか矢印で回す、ホイールで拡大、F 宇宙船を追う、Esc 終わる。
（viewer/make_found.py が作ったファイル）
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import view_found

NAME = 'S3-58-5-p8'
KIND = 'ship'
NOTE = '周期 8・速さ c/2・新しい'
PATTERN = """\
3D version=1 size=32 pos=12,12,12
x=4 y=7 z=7 rule=3D5,8/5
3$b2o/4$o2bo2$b2o/5$b2o$b2o/b2o5$4o$b2o/$o2bo/2$b2o$4o/$b2o$b2o$b2o!
"""

if __name__ == "__main__":
    view_found.play(NAME, KIND, NOTE, PATTERN)
