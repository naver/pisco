#!/bin/bash
#SBATCH -n 1
#SBATCH -p gpu-be
#SBATCH --gres=gpu:0
#SBATCH --cpus-per-task=1
#SBATCH --mem=4G
#SBATCH --time=0:15:00
#SBATCH --output=/beegfs/scratch/user/hdejean/pisco/expQ/longread/dctl_%j.out
#SBATCH --error=/beegfs/scratch/user/hdejean/pisco/expQ/longread/dctl_%j.out
# Campaign longread, known-positive control of Delta_drop (CAMPAIGN.md Decision gates): scripts/longdoc/length_effect.py
# (run, never edit) on arm U's four recorded files per seed must give the recorded D (expQ/longdoc/length/U_D_pages_s4X_judge.json)
# within 0.1 pt at n 1,407 (p10 / p40 ids end in __p10 / __p40: --strip_bucket pairs them), and exactly 0 for a file paired with itself. Exit 0 = PASS, 1 = FAIL. CPU only, stdlib python.
source ~/.bashrc; R=/beegfs/scratch/user/hdejean/pisco; cd $R; O=$R/expQ/longread/length; mkdir -p $O
echo "FACTORS kind=dctl arm=T_ctl"; git rev-parse --short HEAD; md5sum scripts/longdoc/length_effect.py | cut -c1-8,33-
L=expQ/longdoc; P=mm_docqa_pisco_k1000_px1003520; T=longdoc_pages_1500
for s in 42 43; do
  U=$L/u_r$s/eval/${P}_keep0125_attn_global_cml1024_mnt512_$T; E=$L/e_r$s/eval/${P}_cml1024_mnt512_$T
  python3 -I scripts/longdoc/length_effect.py +${U}_p40.json -${E}_p40.json -${U}_p10.json +${E}_p10.json --strip_bucket --json $O/ctl_U_D_s$s.json || exit 1
  python3 -I scripts/longdoc/length_effect.py +${E}_p10.json -${E}_p10.json --strip_bucket --json $O/ctl_self_s$s.json || exit 1
done
python3 -I - "$O" <<'EOF'
import json, sys
o, ok = sys.argv[1], True
for s in (42, 43):
    rec = json.load(open(f"expQ/longdoc/length/U_D_pages_s{s}_judge.json"))["mean"]
    new, me = json.load(open(f"{o}/ctl_U_D_s{s}.json")), json.load(open(f"{o}/ctl_self_s{s}.json"))
    a = abs(new["mean"] - rec) <= 0.001 and new["n"] == 1407
    b = me["mean"] == 0.0 and me["pos"] == me["neg"] == 0 and me["n"] == 1407
    print(f"s{s}: D {new['mean']:+.4f} vs recorded {rec:+.4f} n={new['n']} -> {'OK' if a else 'FAIL'}; self-pair {me['mean']:+.4f} n={me['n']} -> {'OK' if b else 'FAIL'}")
    ok &= a and b
print("DCTL", "PASS" if ok else "FAIL"); sys.exit(0 if ok else 1)
EOF
RC=$?; echo "=== EXIT CODE $RC ==="; exit $RC
