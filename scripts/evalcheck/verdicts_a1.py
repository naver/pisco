import sys; sys.path.insert(0,__import__('os').path.dirname(__import__('os').path.abspath(__file__)))
from load import *
M,ids=load()
n=len(ids); print('n common',n)
J=lambda k,q: int(M[k][q]['judge']==1)
src=lambda q: M['U'][q]['source']
print('\n== judge accuracy by source (%), and containment match (%)')
print(f"{'model':7s} {'all':>6s} {'info':>6s} {'slide':>6s} {'mpdoc':>6s} | {'match':>6s} {'EM':>6s} | judge=1&match=0  judge=0&match=1")
for k in M:
    acc=lambda s=None: 100*sum(J(k,q) for q in ids if s is None or src(q)==s)/max(1,sum(1 for q in ids if s is None or src(q)==s))
    m=100*sum(M[k][q]['match'] for q in ids)/n; em=100*sum(M[k][q]['em'] for q in ids)/n
    a=sum(1 for q in ids if J(k,q)==1 and M[k][q]['match']==0); b=sum(1 for q in ids if J(k,q)==0 and M[k][q]['match']==1)
    print(f"{k:7s} {acc():6.1f} {acc('infovqa'):6.1f} {acc('slidevqa'):6.1f} {acc('mpdocvqa'):6.1f} | {m:6.1f} {em:6.1f} | {a:5d} ({100*a/n:.1f}%)   {b:5d} ({100*b/n:.1f}%)")
print('\n== pairwise: verdict disagreement (% of 1,500), net difference (pt), identical prediction strings (%)')
pairs=[('P42','P43'),('D42','D43'),('QV42','QV43'),('P42','D42'),('P43','D43'),('D42','QV42'),('D43','QV43'),('P42','QV42'),('P42','r4_42'),('P42','OSC42'),('P42','U'),('P42','Uq'),('U','Uq'),('Ds2','D42'),('Ds2','QVs2')]
for a,b in pairs:
    dis=sum(1 for q in ids if J(a,q)!=J(b,q)); net=sum(J(b,q)-J(a,q) for q in ids)
    same=sum(1 for q in ids if M[a][q]['prediction'].strip().lower()==M[b][q]['prediction'].strip().lower())
    print(f"{a:6s} vs {b:6s}: disagree {100*dis/n:5.1f}%   {b}-{a} {100*net/n:+5.1f} pt   same answer text {100*same/n:5.1f}%")
C=['P42','P43','D42','D43','QV42','QV43']
cnt=collections.Counter(sum(J(k,q) for k in C) for q in ids)
print('\n== six compressed finetunes (P,D,QV x 2 seeds): number of models right per question')
for i in range(7): print(f"  right in {i}/6: {cnt[i]:4d} ({100*cnt[i]/n:.1f}%)")
print('\n== cross with the uncompressed decoder U')
for lab,cond in [('right in 6/6',lambda s:s==6),('right in 0/6',lambda s:s==0),('mixed 1-5',lambda s:0<s<6)]:
    qs=[q for q in ids if cond(sum(J(k,q) for k in C))]
    u=sum(J('U',q) for q in qs)
    print(f"  {lab:13s}: {len(qs):4d} questions; U right on {u} ({100*u/len(qs):.1f}%), U wrong on {len(qs)-u}")
uw=[q for q in ids if J('U',q)==0]
print(f"\n== U wrong: {len(uw)}; of them compressed right in >=4/6: {sum(1 for q in uw if sum(J(k,q) for k in C)>=4)}; right in 0/6: {sum(1 for q in uw if sum(J(k,q) for k in C)==0)}")
# expected score if questions were per-model coin flips with per-question p: decomposition of the gap
core=[q for q in ids if sum(J(k,q) for k in C)==0 and J('U',q)==1]
print(f"hard core (U right, all 6 compressed wrong): {len(core)} = {100*len(core)/n:.1f} pt of the gap; by source:",collections.Counter(src(q) for q in core))
mix=[q for q in ids if 0<sum(J(k,q) for k in C)<6]
print(f"mixed questions: mean compressed accuracy on them {100*sum(sum(J(k,q) for k in C) for q in mix)/(6*len(mix)):.1f}%, U accuracy on them {100*sum(J('U',q) for q in mix)/len(mix):.1f}%")
json.dump({'core':core,'mixed':mix,'uw':uw},open('/beegfs/scratch/user/hdejean/pisco/expQ/evalcheck/sets.json','w'))
