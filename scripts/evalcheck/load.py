import json, re, itertools, collections
R='/beegfs/scratch/user/hdejean/pisco/expQ/'
S='_px1003520_mnt512_mm_docqa_1500_1m.json'
FILES={
 'U'   :'base_qwen35_4b/eval/mm_docqa_base'+S,
 'Uq'  :'base_qwen35_4b/eval/mm_docqa_base_px251904_minpx65536_mnt512_mm_docqa_1500_1m.json',
 'P42' :'firstshot/ctl_P_s42/eval/mm_docqa_pisco'+S,
 'P43' :'firstshot/ctl_P_s43/eval/mm_docqa_pisco'+S,
 'D42' :'firstshot/ft_D_s42/eval/mm_docqa_pisco'+S,
 'D43' :'firstshot/ft_D_s43/eval/mm_docqa_pisco'+S,
 'QV42':'qgen/ft_QV_s42/eval/mm_docqa_pisco'+S,
 'QV43':'qgen/ft_QV_s43/eval/mm_docqa_pisco'+S,
 'Ds2' :'qgen/D_s2/eval/mm_docqa_pisco'+S,
 'QVs2':'qgen/QV/eval/mm_docqa_pisco'+S,
 'r4_42':'lowrate/m_s42/eval/mm_docqa_pisco_r4'+S,
 'r4_43':'lowrate/m_s43/eval/mm_docqa_pisco_r4'+S,
 'OSC42':'qcomp/ft_qd_s42/eval/mm_docqa_pisco_px1003520_qd_mnt512_mm_docqa_1500_1m.json',
 'OSC43':'qcomp/ft_qd_s43/eval/mm_docqa_pisco_px1003520_qd_mnt512_mm_docqa_1500_1m.json',
}
def load():
    M={}
    for k,f in FILES.items():
        d=json.load(open(R+f))
        M[k]={r['query_id']:r for r in d['records']}
    ids=sorted(set.intersection(*[set(v) for v in M.values()]))
    return M,ids
