import json,glob,collections,sys
R=[json.loads(l) for f in ('k_0.jsonl','k_1.jsonl','k_2.jsonl') if glob.glob(f) for l in open(f)]
R={r['id']:r for r in R}; R=list(R.values())
print('n',len(R),'ok',sum(r['ok'] for r in R),'fail',[ (r['id'],r.get('error'),r.get('left'),r.get('missing'),r.get('extra')) for r in R if not r['ok']])
G=[r for r in R if r['ok']]
print('span',collections.Counter(r['best'][1] if r['best'] else None for r in G))
print('longest dirty',max(r['longest_dirty'] for r in G),'clean phases min',min(r['clean_phases'] for r in G),'kbroken>0',sum(r['kbroken']>0 for r in G))
o=[r for r in G if r['out_lo'][0]<10**8]
print('with cells outside both tubes',len(o),'of',len(G))
rel=[[r['out_lo'][i]-r['C'][i] for i in range(3)]+[r['out_hi'][i]-r['C'][i] for i in range(3)] for r in o]
if rel: print('outside box rel. to crossing: min',[min(x[i] for x in rel) for i in range(3)],'max',[max(x[i+3] for x in rel) for i in range(3)])
rel=[[r['D_lo'][i]-r['C'][i] for i in range(3)]+[r['D_hi'][i]-r['C'][i] for i in range(3)] for r in G]
print('disturbance box rel.: min',[min(x[i] for x in rel) for i in range(3)],'max',[max(x[i+3] for x in rel) for i in range(3)])
sz=collections.Counter(tuple(r['out_hi'][i]-r['out_lo'][i]+1 for i in range(3)) for r in o); print('largest outside boxes',sorted(sz,key=lambda t:-t[0]*t[1]*t[2])[:5])
