"""論理回路：logic_3-6-5_counter_minus（ルール 3D3,6/5）

カウンタの −1：宇宙船を当てて静物を反対へ 15 マス動かす（数を 1 減らす）

このファイルだけで形を持っているので、そのまま実行すれば動く（動かす部分は viewer/view_found.py）。
  python viewer/found/logic_3-6-5_counter_minus.py
元のファイル：search/runs/logic_3-6-5_counter_minus.rle3
操作：Space 停止・再開、→ 1 世代（停止中）、R 最初から、+/- 速さ、ドラッグか矢印で回す、ホイールで拡大、F 宇宙船を追う、Esc 終わる。
（viewer/make_found.py が作ったファイル）
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import view_found

NAME = 'logic_3-6-5_counter_minus'
KIND = 'logic'
NOTE = 'カウンタの −1：宇宙船を当てて静物を反対へ 15 マス動かす（数を 1 減らす）'
PATTERN = """\
3D version=1 size=100 pos=12,12,12
x=8 y=8 z=76 rule=3D3,6/5
3$3b2o$3b2o2/$3b2o$2bo2bo$bob2obo$bob2obo$2bo2bo$3b2o/$2bo2bo$bo4bo3$bo4bo$2bo2bo2/$2b4o$bo4bo$bob2obo$bob2obo$bo4bo$2b4o2/o6bo7$o6bo/2b4o$2b4o$2o4b2o$2o4b2o$2o4b2o$2o4b2o$2b4o$2b4o/2bo2bo2$o6bo3$o6bo2$2bo2bo/2bo2bo2$o6bo3$o6bo2$2bo2bo/2b4o$2b4o$2o4b2o$2o4b2o$2o4b2o$2o4b2o$2b4o$2b4o/o6bo7$o6bo2/$2b4o$bo4bo$bob2obo$bob2obo$bo4bo$2b4o2/$2bo2bo$bo4bo3$bo4bo$2bo2bo/$3b2o$2bo2bo$bob2obo$bob2obo$2bo2bo$3b2o15/3$3b2o$3b2o2/3$3b2o$3b2o/3$3b2o$3b2o4/$2bo2bo$bo4bo3$bo4bo$2bo2bo/$3b2o$2bo2bo$bob2obo$bob2obo$2bo2bo$3b2o35/3$3b2o$3b2o!
"""

if __name__ == "__main__":
    view_found.play(NAME, KIND, NOTE, PATTERN)
