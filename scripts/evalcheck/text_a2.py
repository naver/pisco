"""Plain-text sets: for a WRONG answer, is it another span of the passages (picked from the wrong place) or not in them?
   Then a sample of cases with the sentence around the gold answer and around the wrong answer."""
import sys, os, json, re, random, collections
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from text_a1 import load, SETS
STOP={'the','and','for','are','was','were','with','that','this','from','has','have','had','not','his','her','its','their','they','she','him','who','what','which','when','where','how','many','much','percent','percentage','yes','of','in','on','to','a','an','is','it','by','at','as','be','or','did','does','do','than','more','about','there','been','into','after','before','over','also','both','one','two'}
tok=lambda s: [w for w in re.findall(r'[a-z0-9]+(?:\.[0-9]+)?',s.lower()) if w not in STOP and (len(w)>2 or w.isdigit())]
random.seed(3)
for name,suf in SETS.items():
    M,ids=load(suf); J=lambda k,q:int(M[k][q]['judge']==1)
    T={json.loads(l)['query_id']:json.loads(l) for l in open(f'/beegfs/scratch/user/hdejean/pisco/expQ/evalcheck/text_{"mrqa_ood" if name=="mrqa" else "hotpotqa"}_1500.jsonl')}
    C=['P42','P43','D42','D43','QV42','QV43']
    isnum=lambda q: any(re.search(r'\d',a) for a in M['U'][q]['answers'])
    print(f"\n===== {name}: wrong answers of six compressed finetunes, questions the uncompressed decoder gets right and whose gold answer is written in the passages")
    for lab,f in [('number answers',isnum),('word answers',lambda q: not isnum(q))]:
        by=collections.defaultdict(collections.Counter)
        for q in ids:
            if not f(q) or not J('U',q): continue
            text=' '.join(T[q]['docs']); page=set(tok(text))
            g=[set(tok(a)) for a in M['U'][q]['answers']]
            if not any(x and x<=page for x in g): continue
            src=M['U'][q]['source'].replace('mrqa_','').replace('hotpot_','')
            for k in C:
                if J(k,q): continue
                p=set(tok(M[k][q]['prediction']))-set(tok(M['U'][q]['query']))
                if not p: by[src]['only question words']+=1; continue
                sh=len(p&page)/len(p)
                by[src]['all in the passages' if sh==1 else 'none in the passages' if sh==0 else 'partly']+=1
        tot=collections.Counter()
        for s,c in sorted(by.items()):
            n=sum(c.values()); tot.update(c)
            if n>=15: print(f"  {lab:14s} {s:20s} wrong {n:4d}: all words of the wrong answer are in the passages {100*c['all in the passages']/n:3.0f}%  partly {100*c['partly']/n:3.0f}%  none {100*c['none in the passages']/n:3.0f}%")
        n=sum(tot.values()); print(f"  {lab:14s} {'ALL':20s} wrong {n:4d}: all in the passages {100*tot['all in the passages']/n:3.0f}%  partly {100*tot['partly']/n:3.0f}%  none {100*tot['none in the passages']/n:3.0f}%")
    if len(sys.argv)>1:
        want=sys.argv[1].split(',')
        qs=[q for q in ids if J('U',q) and sum(J(k,q) for k in C)==0 and any(w in M['U'][q]['source'] for w in want)]
        random.shuffle(qs)
        def ctx(text,s,w=110):
            i=text.lower().find(s.lower()); 
            return '(not found verbatim)' if i<0 else '…'+text[max(0,i-w):i+len(s)+w].replace('\n',' ')+'…'
        for q in qs[:int(sys.argv[2])]:
            r=M['U'][q]; text=' '.join(T[q]['docs'])
            print(f"\n[{r['source']}] Q: {r['query'][:200]}\n  GOLD: {r['answers'][:2]}   uncompressed: {r['prediction'][:80]}")
            print('  compressed: '+' | '.join(M[k][q]['prediction'][:40].replace(chr(10),' ') for k in C))
            print('  text near GOLD : '+ctx(text,r['answers'][0]))
            wp=M['P42'][q]['prediction'].strip().rstrip('.'); print('  text near WRONG: '+ctx(text,wp))
