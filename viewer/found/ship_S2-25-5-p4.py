"""宇宙船：S2-25-5-p4（ルール 3D2,5/5）

周期 4・速さ c/4・新しい

このファイルだけで形を持っているので、そのまま実行すれば動く（動かす部分は viewer/view_found.py）。
  python viewer/found/ship_S2-25-5-p4.py
元のファイル：search/ships/S2-25-5-p4.rle3
操作：Space 停止・再開、→ 1 世代（停止中）、R 最初から、+/- 速さ、ドラッグか矢印で回す、ホイールで拡大、F 宇宙船を追う、Esc 終わる。
（viewer/make_found.py が作ったファイル）
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import view_found

NAME = 'S2-25-5-p4'
KIND = 'ship'
NOTE = '周期 4・速さ c/4・新しい'
PATTERN = """\
3D version=1 size=32 pos=13,13,13
x=4 y=6 z=4 rule=3D2,5/5
bo2$2bo$2bo2$bo/2bo$o2bo$o$o$o2bo$2bo/bo$2bo3$2bo$bo/2$bo$bo!
"""

if __name__ == "__main__":
    view_found.play(NAME, KIND, NOTE, PATTERN)
