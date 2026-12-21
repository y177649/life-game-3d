"""宇宙船：ship_3-6-5_p20_3c4（ルール 3D3,6/5）

3,6/5 の銃が出す宇宙船。周期 20 で 15 マス進む（3c/4）。論理回路の信号に使う

このファイルだけで形を持っているので、そのまま実行すれば動く（動かす部分は viewer/view_found.py）。
  python viewer/found/ship_3-6-5_p20_3c4.py
元のファイル：search/runs/ship_3-6-5_p20_3c4.rle3
操作：Space 停止・再開、→ 1 世代（停止中）、R 最初から、+/- 速さ、ドラッグか矢印で回す、ホイールで拡大、F 宇宙船を追う、Esc 終わる。
（viewer/make_found.py が作ったファイル）
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import view_found

NAME = 'ship_3-6-5_p20_3c4'
KIND = 'ship'
NOTE = '3,6/5 の銃が出す宇宙船。周期 20 で 15 マス進む（3c/4）。論理回路の信号に使う'
PATTERN = """\
3D version=1 size=64 pos=27,27,27
x=6 y=9 z=6 rule=3D3,6/5
7$bo2bo$2b2o/7$o4bo$bo2bo/2b2o2$2b2o$2b2o5$ob2obo/2b2o2$2b2o$2b2o5$ob2obo/7$o4bo$bo2bo/7$bo2bo$2b2o!
"""

if __name__ == "__main__":
    view_found.play(NAME, KIND, NOTE, PATTERN)
