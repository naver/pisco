import sys, random; sys.path.insert(0,__import__('os').path.dirname(__import__('os').path.abspath(__file__)))
from load import *
M,ids=load(); n=len(ids); random.seed(7)
J=lambda k,q: int(M[k][q]['judge']==1)
C=['P42','P43','D42','D43','QV42','QV43']
ns=lambda q: sum(J(k,q) for k in C)
sh=lambda s,m=60: (s[:m]+'…') if len(s)>m else s
def show(q,models=('U','P42','P43','D42','D43','QV42','QV43','r4_42','OSC42')):
    r=M['U'][q]
    print(f"[{r['source'][:5]}] Q: {sh(r['query'],150)}\n    GOLD: {r['answers'][:3]}")
    print('    '+' | '.join(f"{k}{'✓' if J(k,q) else '✗'} {sh(M[k][q]['prediction'].replace(chr(10),' '),38)}" for k in models))
which=sys.argv[1]
if which=='core':
    qs=[q for q in ids if ns(q)==0 and J('U',q)==1]; random.shuffle(qs)
    print(f'##### HARD CORE: U right, 0/6 compressed right ({len(qs)}), sample 28')
    for q in qs[:28]: show(q)
if which=='mixed':
    qs=[q for q in ids if 2<=ns(q)<=4 and J('U',q)==1]; random.shuffle(qs)
    print(f'##### MIXED: 2-4 of 6 compressed right, U right ({len(qs)}), sample 22')
    for q in qs[:22]: show(q)
if which=='label':
    norm=lambda s: re.sub(r'[^a-z0-9%.]+',' ',s.lower()).strip()
    uw=[q for q in ids if J('U',q)==0]
    ag=[q for q in uw if collections.Counter(norm(M[k][q]['prediction']) for k in C).most_common(1)[0]==(norm(M['U'][q]['prediction']),collections.Counter(norm(M[k][q]['prediction']) for k in C).most_common(1)[0][1]) and collections.Counter(norm(M[k][q]['prediction']) for k in C).most_common(1)[0][1]>=4]
    random.shuffle(ag)
    print(f'##### U wrong AND >=4/6 compressed give the same answer as U ({len(ag)}), sample 20')
    for q in ag[:20]:
        show(q,('U','P42')); print('    judge on U:',sh(M['U'][q]['judge_raw'],170))
if which=='judge':
    a=[q for q in ids if J('P42',q)==1 and M['P42'][q]['match']==0]; b=[q for q in ids if J('P42',q)==0 and M['P42'][q]['match']==1]
    random.shuffle(a); random.shuffle(b)
    print(f'##### judge YES but no string match ({len(a)}), sample 12')
    for q in a[:12]: show(q,('P42',)); print('    judge:',sh(M['P42'][q]['judge_raw'],170))
    print(f'##### judge NO but string match ({len(b)}), sample 12')
    for q in b[:12]: show(q,('P42',)); print('    judge:',sh(M['P42'][q]['judge_raw'],170))
