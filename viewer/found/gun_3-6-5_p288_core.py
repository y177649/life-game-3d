"""銃：gun_3-6-5_p288_core（ルール 3D3,6/5）

銃 1 の最初に見つかった形（212 セル。最初は周期 288 と測った）

このファイルだけで形を持っているので、そのまま実行すれば動く（動かす部分は viewer/view_found.py）。
  python viewer/found/gun_3-6-5_p288_core.py
元のファイル：search/runs/gun_3-6-5_p288_core.rle3
操作：Space 停止・再開、→ 1 世代（停止中）、R 最初から、+/- 速さ、ドラッグか矢印で回す、ホイールで拡大、F 宇宙船を追う、Esc 終わる。
（viewer/make_found.py が作ったファイル）
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import view_found

NAME = 'gun_3-6-5_p288_core'
KIND = 'gun'
NOTE = '銃 1 の最初に見つかった形（212 セル。最初は周期 288 と測った）'
PATTERN = """\
3D version=1 size=96 pos=28,28,28
x=10 y=16 z=39 rule=3D3,6/5
6$3bo2bo3$3bo2bo18/4b2o$4b2o13$4b2o$4b2o/4$2o6b2o2$4b2o$3bo2bo$3bo2bo$4b2o2$2o6b2o/4$2o6b2o2$3b4o$3bo2bo$3bo2bo$3b4o2$2o6b2o2/7$4b2o$4b2o/5$2bob2obo2$2bo4bo$2bo4bo2$2bob2obo2/5$2bo4bo5$2bo4bo/4$4b2o$2b2o2b2o$2bo4bo$bo2b2o2bo$bo2b2o2bo$2bo4bo$2b2o2b2o$4b2o/4$3b4o$3bo2bo$b3o2b3o$bo6bo$bo6bo$b3o2b3o$3bo2bo$3b4o3/4$3b4o$3bo2bo$b3o2b3o$bo6bo$bo6bo$b3o2b3o$3bo2bo$3b4o/4$4b2o$2b2o2b2o$2bo4bo$bo2b2o2bo$bo2b2o2bo$2bo4bo$2b2o2b2o$4b2o/5$2bo4bo5$2bo4bo2/5$2bob2obo2$2bo4bo$2bo4bo2$2bob2obo/7$4b2o$4b2o2/6$3b4o$3bo2bo$3bo2bo$3b4o/6$4b2o$3bo2bo$3bo2bo$4b2o!
"""

if __name__ == "__main__":
    view_found.play(NAME, KIND, NOTE, PATTERN)
