"""Plain-text sets: gap by subset and answer type (judge accuracy), six compressed finetunes vs the uncompressed decoder."""
import json, re, collections
R='/beegfs/scratch/user/hdejean/pisco/expQ/'
def files(suffix):
    return {'U':'base_qwen35_4b/eval/mm_docqa_base'+suffix,
            'P42':'firstshot/ctl_P_s42/eval/mm_docqa_pisco'+suffix,'P43':'firstshot/ctl_P_s43/eval/mm_docqa_pisco'+suffix,
            'D42':'firstshot/ft_D_s42/eval/mm_docqa_pisco'+suffix,'D43':'firstshot/ft_D_s43/eval/mm_docqa_pisco'+suffix,
            'QV42':'qgen/ft_QV_s42/eval/mm_docqa_pisco'+suffix,'QV43':'qgen/ft_QV_s43/eval/mm_docqa_pisco'+suffix,
            'T42':'firstshot/ft_Tfull_s42/eval/mm_docqa_pisco'+suffix,'T43':'firstshot/ft_Tfull_s43/eval/mm_docqa_pisco'+suffix}
def load(suffix):
    M={}
    for k,f in files(suffix).items():
        try: M[k]={r['query_id']:r for r in json.load(open(R+f))['records']}
        except FileNotFoundError: print('missing',k,f)
    ids=sorted(set.intersection(*[set(v) for v in M.values()])); return M,ids
SETS={'mrqa':'_px1003520_cml4096_mnt512_text_mrqa_ood_1500.json','hotpot':'_k10_px1003520_cml4096_mnt512_text_hotpotqa_1500.json'}
if __name__=='__main__':
    for name,suf in SETS.items():
        M,ids=load(suf); J=lambda k,q:int(M[k][q]['judge']==1)
        C=[k for k in ('P42','P43','D42','D43','QV42','QV43') if k in M]; T=[k for k in ('T42','T43') if k in M]
        isnum=lambda q: any(re.search(r'\d',a) for a in M['U'][q]['answers'])
        print(f"\n== {name}: n={len(ids)}; compressed = mean of {len(C)} finetunes without text rows; text arm = mean of {len(T)}")
        g=collections.defaultdict(list)
        for q in ids: g[(M['U'][q]['source'].replace('mrqa_','').replace('hotpot_',''),'number' if isnum(q) else 'word')].append(q)
        for (s,t),qs in sorted(g.items()):
            u=100*sum(J('U',q) for q in qs)/len(qs); c=100*sum(J(k,q) for k in C for q in qs)/(len(C)*len(qs)); tt=100*sum(J(k,q) for k in T for q in qs)/(len(T)*len(qs)) if T else float('nan')
            print(f"  {s:20s} {t:6s} n={len(qs):4d}  uncompressed {u:5.1f}%  compressed {c:5.1f}% (gap {u-c:5.1f})  text arm {tt:5.1f}% (gap {u-tt:5.1f})")
        cnt=collections.Counter(sum(J(k,q) for k in C) for q in ids)
        print('  questions right in k of %d compressed models:'%len(C),{k:cnt[k] for k in sorted(cnt)})
