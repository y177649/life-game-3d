"""銃：gun_36_5_p96_c34_1（ルール 3D3,6/5）

2 種類目の銃の候補（128 セル）

このファイルだけで形を持っているので、そのまま実行すれば動く（動かす部分は viewer/view_found.py）。
  python viewer/found/gun_36_5_p96_c34_1.py
元のファイル：search/runs/gun_36_5_p96_c34_1.rle3
操作：Space 停止・再開、→ 1 世代（停止中）、R 最初から、+/- 速さ、ドラッグか矢印で回す、ホイールで拡大、F 宇宙船を追う、Esc 終わる。
（viewer/make_found.py が作ったファイル）
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import view_found

NAME = 'gun_36_5_p96_c34_1'
KIND = 'gun'
NOTE = '2 種類目の銃の候補（128 セル）'
PATTERN = """\
3D version=1 size=96 pos=42,42,42
x=12 y=12 z=12 rule=3D3,6/5
bo8bo2$bo8bo7$bo8bo2$bo8bo/o10bo$obo6bobo$2bo6bo7$2bo6bo$obo6bobo$o10bo/bo8bo2$bo8bo$6b2o5$6b2o$bo8bo2$bo8bo/2$6b2o7$6b2o/3$5bo2bo2$5b2o$5b2o2$5bo2bo/$4bo4bo$4bo4bo$4bo4bo$4bo4bo3$4bo4bo$4bo4bo$4bo4bo$4bo4bo/$4bo4bo$4bo4bo$4bo4bo$4bo4bo3$4bo4bo$4bo4bo$4bo4bo$4bo4bo/3$5bo2bo2$5b2o$5b2o2$5bo2bo/2$6b2o7$6b2o/bo8bo2$bo8bo$6b2o5$6b2o$bo8bo2$bo8bo/o10bo$obo6bobo$2bo6bo7$2bo6bo$obo6bobo$o10bo/bo8bo2$bo8bo7$bo8bo2$bo8bo!
"""

if __name__ == "__main__":
    view_found.play(NAME, KIND, NOTE, PATTERN)
