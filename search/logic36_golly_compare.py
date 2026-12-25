"""logic36_golly_cut.py の箱を 3D.lua で 24 世代動かした結果と、速い計算の盤面を比べる。usage: python logic36_golly_compare.py 場所 名前（場所/w に箱、場所/out に 3D.lua の結果）"""
import sys,json,glob,numpy as np
S,nm=sys.argv[1:3]; G=24; g=json.load(open(f"{S}/w/{nm}.json")); ok=tot=0; bad=[]; cont=all(b-a==24 for a,b in zip(g,g[1:])); s0=0
rd=lambda p:{tuple(int(v)+50 for v in l.split()) for l in open(p)}
for i in range(len(g)):
    f=f"{nm}_{i:03d}"; a=rd(f"{S}/out/{f}.0"); s0+=a==set(map(tuple,np.load(f"{S}/w/{f}_start.npy").tolist())); e={c for c in rd(f"{S}/out/{f}.end") if all(G<=v<100-G for v in c)}; w=set(map(tuple,np.load(f"{S}/w/{f}_want.npy").tolist())); tot+=len(w); ok+=e==w
    if e!=w: bad.append(i)
print(nm,"箱",len(g),"世代",g[0],"〜",g[-1]+24,"切れ目なし" if cont else f"切れ目あり({sum(b-a!=24 for a,b in zip(g,g[1:]))}か所)","はじめが同じ",s0,"24世代後の内側が一致",ok,"のべセル",tot,"違う箱",bad[:5])
