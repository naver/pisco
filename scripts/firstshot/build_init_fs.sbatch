#!/bin/bash
#SBATCH -n 1
#SBATCH -p gpu-be
#SBATCH --gres=gpu:0
#SBATCH --cpus-per-task=2
#SBATCH --mem=24G
#SBATCH --time=0:20:00
#SBATCH --output=/beegfs/scratch/user/hdejean/pisco/expQ/firstshot/build_init_fs_%j.out
#SBATCH --error=/beegfs/scratch/user/hdejean/pisco/expQ/firstshot/build_init_fs_%j.out
#
# Campaign firstshot, arm T-frozen (hand-off aedef7): build its start model for each seed given.
#   init_T_s<seed> = a copy of arm A's finetune expQ/firstshot/ft_D_s<seed>/model (QA-trained compressor/ +
#                    connector.pt + config.json) with decoder_state.pt REPLACED by the new stage 2's decoder
#                    (expQ/firstshot/D/model, arm A's own start).
#   PISCO.from_pretrained reads exactly decoder_state.pt, compressor/compressor_state.pt, connector.pt, config.json.
# Asserts (exit 4 on any failure, the dir is left as init_s<seed>.FAILED for inspection):
#   md5: decoder_state == stage-2's; compressor_state, connector, config == R's;
#   torch: swapped decoder_state has R's key names and shapes; dtype differences are reported, not a failure.
# Never overwrites: an existing init_s<seed> -> exit 3.
# Usage: expmon launch --exp firstshot --stage build scripts/firstshot/build_init_fs.sbatch 42 43

source ~/.bashrc
ROOT=/beegfs/scratch/user/hdejean/pisco; cd $ROOT
S2=$ROOT/expQ/firstshot/D/model
[ $# -ge 1 ] || { echo "usage: build_init_fs.sbatch SEED [SEED ...]"; exit 2; }
echo "FACTORS kind=build_init seeds=$* decoder_from=firstshot_D"
git rev-parse --short HEAD
RC=0
for SEED in "$@"; do
  case "$SEED" in
    42|43) R=$ROOT/expQ/firstshot/ft_D_s$SEED/model ;;
    *) echo "no reference for seed $SEED"; exit 2 ;;
  esac
  [ -f "$R/config.json" ] && [ -f "$S2/decoder_state.pt" ] || { echo "missing $R or $S2"; exit 2; }
  OUT=$ROOT/expQ/firstshot/init_T_s$SEED
  if [ -e "$OUT" ]; then echo "refusing to overwrite $OUT"; exit 3; fi
  TMP=$OUT.building_$SLURM_JOB_ID
  echo "== seed $SEED: R=$R -> $OUT"
  cp -a "$R" "$TMP" || exit 4
  cp --preserve=mode "$S2/decoder_state.pt" "$TMP/decoder_state.pt" || exit 4
  OK=1
  chk() { a=$(md5sum < "$1" | cut -c1-32); b=$(md5sum < "$2" | cut -c1-32)
          if [ "$a" = "$b" ]; then echo "  md5 OK   $3 ${a:0:8}"; else echo "  md5 FAIL $3 $a vs $b"; OK=0; fi; }
  chk "$TMP/decoder_state.pt"                "$S2/decoder_state.pt"                "decoder_state.pt == stage-2"
  chk "$TMP/compressor/compressor_state.pt"  "$R/compressor/compressor_state.pt"  "compressor_state.pt == R"
  chk "$TMP/connector.pt"                    "$R/connector.pt"                    "connector.pt == R"
  chk "$TMP/config.json"                     "$R/config.json"                     "config.json == R"
  R_DEC="$R/decoder_state.pt" NEW_DEC="$TMP/decoder_state.pt" pixi run python - <<'PY' || OK=0
import os, sys, torch
a = torch.load(os.environ["R_DEC"], weights_only=True, map_location="cpu")
b = torch.load(os.environ["NEW_DEC"], weights_only=True, map_location="cpu")
ka, kb = set(a), set(b)
bad = sorted(ka ^ kb)
shape = [k for k in ka & kb if a[k].shape != b[k].shape]
# dtypes may differ here and are only reported: the stage-2 decoder is saved in float32, arm A's finetune in bf16;
# arm A itself started from this float32 file (ft_T.sbatch sets torch_dtype=bfloat16 at load, as ft_fs.sbatch did)
dt = sum(a[k].dtype != b[k].dtype for k in ka & kb)
same = sum(torch.equal(a[k], b[k]) for k in ka & kb)
print(f"  keys R {len(ka)}  swapped {len(kb)}  only-one-side {len(bad)}  shape mismatch {len(shape)}  dtype differs {dt} (reported)  "
      f"tensors identical to R {same}/{len(ka & kb)} (must be < all: the decoder was reset)")
for k in bad[:10] + shape[:10]: print("   ", k)
sys.exit(0 if not bad and not shape and same < len(ka & kb) else 1)
PY
  {
    echo "built by job $SLURM_JOB_ID on $(hostname) $(date -Is)"
    echo "R (compressor/, connector.pt, config.json, tokenizer): $R"
    echo "decoder_state.pt: $S2/decoder_state.pt"
  } > "$TMP/PROVENANCE.txt"
  if [ $OK = 1 ]; then mv "$TMP" "$OUT"; echo "  BUILT $OUT"; else mv "$TMP" "$OUT.FAILED"; echo "  FAILED seed $SEED"; RC=4; fi
done
echo "=== EXIT CODE $RC ==="; exit $RC
