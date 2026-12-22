"""解説動画の立ち絵（坂本アヒルさんの「ずんだもん立ち絵素材 2.3」「四国めたん立ち絵素材 2.1」）の PSD から、表情 × 口 × まばたきの PNG を書き出す（psd-tools が要る）。素材と書き出した絵は git に入れない。
usage: python -X utf8 explain_art.py 素材のフォルダ      （z/…psd と m/…psd を読み、png/ に書く）"""
import glob
import os
import sys

from PIL import Image
from psd_tools import PSDImage

SEE = "目セット"
BASE = {"ず": {"*服装1": "*いつもの服", "!眉": "*普通眉", "!枝豆": "*枝豆通常", "!顔色": "*ほっぺ", "白目": "*普通白目", "黒目": "*カメラ目線"}, "め": {"!眉": "*太眉ごきげん", "!顔色": "*普通2", "白目": "*普通白目", "黒目": "*カメラ目線"}}
POSE = {  # 表情：腕（右, 左）、口（閉じ, 半分, 開き）、目、そのほか
    "ず": {"ふつう": (("*基本", "*基本"), ("*むふ", "*お", "*ほあー"), SEE, {}), "わーい": (("*手を挙げる", "*手を挙げる"), ("*むふ", "*ほあ", "*ほあー"), "*にっこり", {}), "びっくり": (("*口元", "*口元"), ("*△", "*お", "*んあー"), SEE, {"白目": "*見開き白目", "!眉": "*困り眉1", "!枝豆": "*枝豆萎え", "記号など": "汗1"}), "はてな": (("*腰", "*考える"), ("*ゆ", "*お", "*ほあー"), SEE, {"!眉": "*困り眉1", "黒目": "*目逸らし"})},
    "め": {"ふつう": (("*手をかざす", "*普通"), ("*ほほえみ", "*お", "*わあー"), SEE, {}), "どや": (("*指差す", "*普通"), ("*にやり", "*お", "*わあー"), SEE, {}), "びっくり": (("*普通", "*口元に指"), ("*△", "*お", "*わあー"), SEE, {"!眉": "*太眉こまり", "記号など": "汗"}), "わーい": (("*普通", "*普通"), ("*ほほえみ", "*お", "*わあー"), "*目閉じ2", {})}}
BLINK = {"ず": "*UU", "め": "*目閉じ"}


def main(o):
    os.makedirs(f"{o}/png", exist_ok=True)
    for who, d in (("ず", "z"), ("め", "m")):
        p = PSDImage.open(glob.glob(f"{o}/{d}/*.psd")[0]); G = {}
        for l in p.descendants():
            if l.is_group():
                G.setdefault(l.name.strip().lstrip("!*") if "黒目" in l.name or "腕" in l.name else l.name.strip(), []).append(l)
        G["白目"] = [g for g in p.descendants() if g.is_group() and g.name.strip() == "*目セット"]; suit = "*服装1" if who == "ず" else "*白ロリ服"

        def pick(group, name):
            hit = 0
            for g in G[group]:
                for l in g:
                    n = l.name.strip()
                    if group == "白目" and "白目" not in n or group == "黒目" and not n.startswith("*") or n.startswith("!"):
                        continue
                    if group == "記号など" or n.startswith("*") or group == "!顔色":
                        l.visible = n == name; hit += n == name
            assert hit or group == "記号など", (who, group, name)
        for l in p:
            if l.name.strip() in ("*服装1", "*服装2", "*その他の服", "*白ロリ服"):
                l.visible = l.name.strip() == suit
        for ps, (arm, mouth, eye, more) in POSE[who].items():
            for g, n in ({"記号など": ""} | BASE[who] | more).items():
                pick(g, n)
            pick("右腕", arm[0]); pick("左腕", arm[1])
            for k, m in enumerate(mouth):
                pick("!口", m)
                for b in (0, 1):
                    pick("!目", BLINK[who] if b and eye == SEE else "*目セット" if eye == SEE else eye); im = p.composite(force=True).convert("RGBA"); im.save(f"{o}/png/{who}_{ps}_{k}{b}.png")
            print(who, ps, im.size, flush=True)


if __name__ == "__main__":
    main(sys.argv[1])
