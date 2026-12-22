"""丸ごとの計算の途中の形を、止まった合図が見える時間に写し、logic36_halt.py で調べる。
見える世代（J の最後の 2 つの数）は、論理の計算で、列 Z0 に宇宙船がいる枠から求めた。J の場所は、手元の計算の出力に合わせて書きかえる。
usage: python -X utf8 logic36_watch_halt.py 出力のある場所"""
import json,os,shutil,subprocess,sys,time
S=sys.argv[1]; M='runs/logic_3-6-5_move_layout.json.gz'; B='runs/logic_3-6-5_double_layout.json.gz'
J={'move_0_3':(f'{S}/m/move_0_3',M,'0,3',4,203926,434278),'move_1_1':(f'{S}/g9/run',M,'1,1',6,895126,1125478),'move_2_1':(f'{S}/m/move_2_1',M,'2,1',9,1586326,1816678),
   'double_1_0':(f'{S}/g12/run',B,'1,0',8,1677727,2023279),'move_3_2':(f'{S}/m/move_3_2',M,'3,2',12,2277526,2507878)}
end=time.time()+3*86400
while J and time.time()<end:
    time.sleep(30)                                                          # これがないと、待つ間ずっと CPU を 1 個使い切る
    for n,(p,lay,a,F,lo,hi) in list(J.items()):
        try: g=json.load(open(p+'.json'))['gens']
        except Exception: continue
        if g>hi-1500: print(n,'見える時間を過ぎた',g,flush=True); del J[n]; continue
        if g<lo+20000: continue
        time.sleep(20); f=f'{S}/halt/{n}.npz'; shutil.copy(p+'_now.npz',f)
        r=subprocess.run([sys.executable,'-X','utf8','logic36_halt.py','runs/logic36_parts',lay,a,str(F),p+'_start.npy',f],capture_output=True,text=True,encoding='utf8')
        open(f'{S}/halt/{n}.out','w',encoding='utf8').write(r.stdout+r.stderr); print(n,'世代',g,r.stdout[-300:],r.stderr[-300:],flush=True); del J[n]
