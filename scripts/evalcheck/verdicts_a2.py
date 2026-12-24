import sys; sys.path.insert(0,__import__('os').path.dirname(__import__('os').path.abspath(__file__)))
from load import *
M,ids=load(); n=len(ids)
J=lambda k,q: int(M[k][q]['judge']==1)
C=['P42','P43','D42','D43','QV42','QV43']
norm=lambda s: re.sub(r'[^a-z0-9%.]+',' ',s.lower()).strip()
P=lambda k,q: norm(M[k][q]['prediction'])
gold=lambda q: M['U'][q]['answers']
isnum=lambda q: any(re.search(r'\d',a) for a in gold(q))
ns=lambda q: sum(J(k,q) for k in C)
def bucket(q):
    s=ns(q); return 'all6' if s==6 else 'none' if s==0 else 'mixed'
# 1. answer type
print('== by answer type: gold has a digit vs not')
for lab,f in [('number answer',isnum),('word answer',lambda q: not isnum(q))]:
    qs=[q for q in ids if f(q)]
    cm=100*sum(ns(q) for q in qs)/(6*len(qs)); u=100*sum(J('U',q) for q in qs)/len(qs)
    b=collections.Counter(bucket(q) for q in qs)
    print(f"  {lab:14s} n={len(qs):4d}  U {u:5.1f}%  compressed mean {cm:5.1f}%  gap {u-cm:5.1f} pt | always right {100*b['all6']/len(qs):.0f}% never {100*b['none']/len(qs):.0f}% mixed {100*b['mixed']/len(qs):.0f}%")
# 2. question word
print('== by question opening')
def qw(q):
    t=M['U'][q]['query'].lower()
    for w in ['how many','how much','what percent','what is the percent','which','who','when','where','what','how','is ','are ','does','do ']:
        if t.startswith(w) or (' '+w) in t[:40]: return w.strip()
    return 'other'
g=collections.defaultdict(list)
for q in ids: g[qw(q)].append(q)
for w,qs in sorted(g.items(),key=lambda x:-len(x[1])):
    if len(qs)<25: continue
    cm=100*sum(ns(q) for q in qs)/(6*len(qs)); u=100*sum(J('U',q) for q in qs)/len(qs)
    print(f"  {w:12s} n={len(qs):4d}  U {u:5.1f}%  compressed {cm:5.1f}%  gap {u-cm:5.1f} pt")
# 3. how consistent are the wrong answers
print('== wrong answers of the six compressed models: do they agree with each other?')
for lab,qs in [('never right (0/6)',[q for q in ids if ns(q)==0]),('mixed',[q for q in ids if 0<ns(q)<6])]:
    dist=collections.Counter()
    for q in qs:
        wrong=[P(k,q) for k in C if J(k,q)==0]
        top=collections.Counter(wrong).most_common(1)[0][1]
        dist[ 'all wrong answers identical' if top==len(wrong) and len(wrong)>1 else 'majority identical' if top>len(wrong)/2 and len(wrong)>1 else 'single wrong' if len(wrong)==1 else 'scattered']+=1
    print(f"  {lab}: n={len(qs)}", dict(dist))
# 4. label-noise estimator: U judged wrong, does U say what the compressed majority says?
uw=[q for q in ids if J('U',q)==0]
agree=[q for q in uw if collections.Counter(P(k,q) for k in C).most_common(1)[0][0]==P('U',q) and collections.Counter(P(k,q) for k in C).most_common(1)[0][1]>=4]
print(f"== U judged wrong: {len(uw)}. U's answer = the answer of >=4/6 compressed models: {len(agree)} ({100*len(agree)/n:.1f}% of all questions) -> candidates for a wrong or incomplete gold label")
# 5. refusals / empties / long
def kind(p):
    if not p.strip(): return 'empty'
    if re.search(r"not (mentioned|provided|specified|stated|available|visible|shown|given)|cannot|can't|unable|no information|does not (mention|provide|specify|state)|unanswerable|not enough",p.lower()): return 'refusal'
    return 'answer'
print('== refusals / empty among WRONG answers (% of wrong answers)')
for k in ['U','P42','D42','QV42','r4_42','OSC42','Ds2']:
    w=[q for q in ids if J(k,q)==0]; c=collections.Counter(kind(M[k][q]['prediction']) for q in w)
    L=sorted(len(M[k][q]['prediction']) for q in ids)
    print(f"  {k:6s} wrong {len(w):4d}: refusal {100*c['refusal']/len(w):4.1f}%  empty {100*c['empty']/len(w):4.1f}% | answer length chars median {L[n//2]} p90 {L[int(.9*n)]}")
# 6. numeric near misses on the hard core
core=[q for q in ids if ns(q)==0 and J('U',q)==1]
nm=collections.Counter()
for q in core:
    if not isnum(q): nm['word gold']+=1; continue
    p=M['P42'][q]['prediction']
    nm['prediction has a number (a different one)' if re.search(r'\d',p) else 'prediction has no number']+=1
print('== hard core (U right, 0/6 compressed):',len(core),dict(nm))
# 7. slots and page count on core vs all6
for lab,qs in [('always right',[q for q in ids if ns(q)==6]),('hard core',core),('mixed',[q for q in ids if 0<ns(q)<6])]:
    m=sorted(M['P42'][q]['mems_used'] for q in qs)
    print(f"  {lab:12s} slots used median {m[len(m)//2]}  p10 {m[len(m)//10]} p90 {m[9*len(m)//10]}")
# 8. does majority vote over the six help? and oracle
maj=sum(1 for q in ids if ns(q)>=4); orc=sum(1 for q in ids if ns(q)>=1)
print(f"== majority of 6 right (>=4): {100*maj/n:.1f}%  any of 6 right (oracle): {100*orc/n:.1f}%  mean single: {100*sum(ns(q) for q in ids)/(6*n):.1f}%")
