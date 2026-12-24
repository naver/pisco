import sys; sys.path.insert(0,__import__('os').path.dirname(__import__('os').path.abspath(__file__)))
from load import *
M,ids=load()
J=lambda k,q: int(M[k][q]['judge']==1)
R='/beegfs/scratch/user/hdejean/pisco/expQ/'
ref={r['query_id']:r['text'] for r in json.load(open(R+'rebuild/recall/ref_docqa.json'))['records']}
slotD={r['query_id']:r['text'] for r in json.load(open(R+'firstshot/recall/d_docqa.json'))['records']}
slotP={r['query_id']:r['text'] for r in json.load(open(R+'rebuild/recall/p_docqa.json'))['records']}
qs=[q for q in ids if q in ref]; print('questions with a page transcription:',len(qs))
nums=lambda s: set(x.replace(',','') for x in re.findall(r'\d[\d,]*\.?\d*',s))
def cls(k,q,pagetext):
    # for a WRONG answer with a number: where does the number come from?
    pn=nums(M[k][q]['prediction'])
    if not pn: return 'no number in the answer'
    page=nums(pagetext)
    return 'wrong number IS on the page' if pn & page else 'wrong number is NOT on the page'
print('\n== wrong answers to number questions (gold has a digit AND the gold number is in the uncompressed transcription of the gold page)')
print('   where does the wrong number come from? (reference = the uncompressed transcription of the gold page)')
tot=collections.Counter()
for k in ['P42','P43','D42','D43','QV42','QV43','r4_42','OSC42','U','Uq']:
    c=collections.Counter(); nq=0
    for q in qs:
        g=set().union(*[nums(a) for a in M['U'][q]['answers']])
        if not g or not (g & nums(ref[q])): continue
        nq+=1
        if J(k,q): continue
        c[cls(k,q,ref[q])]+=1
    w=sum(c.values())
    print(f"  {k:6s} number questions {nq}, wrong {w:3d}: on the page {c['wrong number IS on the page']:3d} ({100*c['wrong number IS on the page']/max(1,w):.0f}%)  not on the page {c['wrong number is NOT on the page']:3d} ({100*c['wrong number is NOT on the page']/max(1,w):.0f}%)  no number {c['no number in the answer']:3d}")
print('\n== is the GOLD number in what the slots rebuild? (stage-2 slots, D and P), split by the finetune answer')
for k,sl,lab in [('D42',slotD,'new dataset D'),('P42',slotP,'old dataset P')]:
    a=collections.Counter()
    for q in qs:
        g=set().union(*[nums(x) for x in M['U'][q]['answers']])
        if not g or not (g & nums(ref[q])): continue
        a[(bool(g & nums(sl[q])), J(k,q))]+=1
    n=sum(a.values())
    print(f"  {lab}: gold number in the rebuild {a[(True,1)]+a[(True,0)]} of {n} ({100*(a[(True,1)]+a[(True,0)])/n:.0f}%); answered right when it is: {100*a[(True,1)]/max(1,a[(True,1)]+a[(True,0)]):.0f}%, when it is not: {100*a[(False,1)]/max(1,a[(False,1)]+a[(False,0)]):.0f}%")
    print(f"     wrong answers: {a[(True,0)]} with the gold number in the rebuild, {a[(False,0)]} without")
