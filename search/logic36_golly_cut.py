"""機械を速い計算で「答えに 1 が足される所」まで進め、そのカウンターを中心に、24 世代ごとに一辺 100 マスの箱を RLE3 に書く。比べる相手（24 世代後の内側 52 マス）は、速い計算の盤面そのもの。
usage（search/ で）: W=箱を書く場所 python -X utf8 logic36_golly_cut.py 名前 配置 はじめの数 カウンターの番号 足す前の値 数が変わった世代 その前に数が変わった世代
例: mul runs/logic_3-6-5_mul_layout.json.gz 2,2,0,0 1 1 8010800 7777200
このあと logic36_golly.lua で 3D.lua に流し、logic36_golly_compare.py で比べる（RESEARCH_LOG 108 節）"""
import sys,os,json,time
sys.path.insert(0,os.getcwd())
import numpy as np, logic36_r110 as R
from logic36_events import Events
from logic36_compile import module
from logic36_layout_proof import settle
from logic36_logic import read_layout
from logic36_u22 import build
nm,path,n0,r,v,gc=sys.argv[1],sys.argv[2],[int(x) for x in sys.argv[3].split(",")],int(sys.argv[4]),int(sys.argv[5]),int(sys.argv[6]); W=os.environ["W"]; o="runs/logic36_parts"; G=24
t0=time.time(); R.init(o); D=settle(read_layout(path)); B=np.array(module(o)[0].D["block"],np.int64); b,rows,T0,_,_=build(o,D,n0,lambda *a,**k:None); print(nm,"はじめ 塊",len(rows),"セル",int(b.cnt[rows[:,0]].sum()),round(time.time()-t0),"秒",flush=True)
q=np.array(D["base"][sorted(D["regs"])[r]][0],np.int64); old=set(map(tuple,(B+q+[0,0,15*v]).tolist())); new={(x,y,z+15) for x,y,z in old}; ctr=np.array(min(old))+[0,0,8]; lo=ctr-50
E=Events(rows.copy(),b); assert E.n==4
def box(m=0):
    y=E.rows((lo-m-60,lo+100+m+60)); c=np.concatenate([np.zeros((0,3),np.int64)]+[b.shape[a[0]].astype(np.int64)+a[1:] for a in y])-lo; return c[((c>=0)&(c<100)).all(1)]
def rle(c,p):
    by={}
    for x,y,z in c.tolist(): by.setdefault((y,z),[]).append(x)
    out=[]
    for z in range(100):
        pl=[]
        for y in range(100):
            t="";x=0
            for a in sorted(by.get((y,z),[])): t+=("" if a==x else f"{a-x}b")+"o"; x=a+1
            pl.append(t)
        out.append("$".join(pl).rstrip("$"))
    open(p,"w").write("3D version=1 size=100 pos=0,0,0\nx=100 y=100 z=100 rule=3D3,6/5\n"+"/\n".join(out)+"!\n")
inner=lambda c:c[((c>=G)&(c<100-G)).all(1)]
state=lambda c:set(map(tuple,(c+lo).tolist()))
nearc=lambda c:{x for x in state(c) if all(abs(a-e)<=26 for a,e in zip(x,ctr))}
g=int(sys.argv[7]); E.run(g//4); assert old<=nearc(box()),"はじめの値が違う"
while not new<=nearc(box()): E.run(E.done+600); assert E.done*4<gc+9000
g=E.done*4-20000; print("数が変わったのは世代",g+17600,"〜",g+20000,round(time.time()-t0),"秒",flush=True)
E=Events(rows,b); E.run(g//4); L=[]; c=box(); first=None; assert old<=nearc(c)
while E.done*4<gc+3000:
    g=E.done*4; E.run(E.done+G//4); d=box(); s0,s1=state(c),state(d); near=lambda s:{x for x in s if all(abs(a-e)<=26 for a,e in zip(x,ctr))}
    a0,a1=near(s0),near(s1)
    if a0!=old and a0!=new or a1!=old and a1!=new or (a0==old)!=(a1==old): L.append((g,c,inner(d)))
    if a1==new and first is None: first=E.done*4; print("数が",v,"から",v+1,"になった世代",first,flush=True)
    c=d
    if first and g>first+240: break
print("箱",len(L),"個 世代",L[0][0],"〜",L[-1][0]+G,"セル",min(len(x[1]) for x in L),"〜",max(len(x[1]) for x in L),round(time.time()-t0),"秒",flush=True)
for i,(g,c,w) in enumerate(L): rle(c,f"{W}/{nm}_{i:03d}.rle3"); np.save(f"{W}/{nm}_{i:03d}_start.npy",c); np.save(f"{W}/{nm}_{i:03d}_want.npy",w)
json.dump([x[0] for x in L],open(f"{W}/{nm}.json","w"))
