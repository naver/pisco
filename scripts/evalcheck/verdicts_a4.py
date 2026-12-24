import sys, random; sys.path.insert(0,__import__('os').path.dirname(__import__('os').path.abspath(__file__)))
from load import *
M,ids=load(); n=len(ids)
J=lambda k,q: int(M[k][q]['judge']==1)
def consistent(A,B,lab):
    # A, B = two pairs (2 runs each); gains = both of B right and both of A wrong
    g=[q for q in ids if all(J(k,q) for k in B) and not any(J(k,q) for k in A)]
    l=[q for q in ids if all(J(k,q) for k in A) and not any(J(k,q) for k in B)]
    print(f"  {lab:46s} both-right-vs-both-wrong: +{len(g):3d} / -{len(l):3d}  (net {100*(len(g)-len(l))/n:+.1f} pt)")
    return g,l
print('== consistent changes: questions that flip in BOTH seeds')
print(' real recipe contrasts:')
gD,lD=consistent(['P42','P43'],['D42','D43'],'new dataset D vs old P')
gQ,lQ=consistent(['D42','D43'],['QV42','QV43'],'questions+values QV vs D')
g4,l4=consistent(['P42','P43'],['r4_42','r4_43'],'read at 4 tokens/slot vs P')
gO,lO=consistent(['P42','P43'],['OSC42','OSC43'],'question-aware OSCAR vs P')
print(' fake contrasts (seed noise only, the floor):')
consistent(['P42','D43'],['P43','D42'],'{P42,D43} vs {P43,D42}')
consistent(['P42','D42'],['P43','D43'],'seed 42 pair vs seed 43 pair (P,D)')
consistent(['D42','QV43'],['D43','QV42'],'{D42,QV43} vs {D43,QV42}')
src=lambda q: M['U'][q]['source']
print(' D vs P consistent gains by source:',dict(collections.Counter(src(q) for q in gD)),' losses:',dict(collections.Counter(src(q) for q in lD)))
print('\n== resolution sensitivity: is PISCO losing the same questions that a 4x smaller image loses?')
C=['P42','P43','D42','D43','QV42','QV43']; cm=lambda qs: 100*sum(J(k,q) for k in C for q in qs)/(6*len(qs))
for lab,qs in [('U right, quarter-pixel U right',[q for q in ids if J('U',q) and J('Uq',q)]),('U right, quarter-pixel U WRONG (needs resolution)',[q for q in ids if J('U',q) and not J('Uq',q)]),('U wrong',[q for q in ids if not J('U',q)])]:
    print(f"  {lab:52s} n={len(qs):4d}  compressed mean {cm(qs):5.1f}%  read at 4 tok/slot {100*sum(J('r4_42',q)+J('r4_43',q) for q in qs)/(2*len(qs)):5.1f}%  OSCAR {100*sum(J('OSC42',q)+J('OSC43',q) for q in qs)/(2*len(qs)):5.1f}%")
print('\n== stage 2 read straight -> after the finetune (new dataset D)')
a=sum(1 for q in ids if J('Ds2',q) and not J('D42',q)); b=sum(1 for q in ids if not J('Ds2',q) and J('D42',q))
print(f"  finetune fixes {b} questions and breaks {a} (net {100*(b-a)/n:+.1f} pt)")
print('\n== power of one paired comparison (n 1,500)')
import math
for d in (0.124,0.155):
    se=100*math.sqrt(d/n); print(f"  discordant share {d:.3f}: SE {se:.2f} pt, 95% CI half-width {1.96*se:.1f} pt, smallest gain seen 80% of the time {2.8*se:.1f} pt")
json.dump({'gD':gD,'lD':lD,'gQ':gQ,'lQ':lQ},open('/beegfs/scratch/user/hdejean/pisco/expQ/evalcheck/cons.json','w'))
