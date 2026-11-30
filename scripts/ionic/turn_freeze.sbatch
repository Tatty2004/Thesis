#!/bin/bash
# Freeze the turn-end net (2026-11-30): score every candidate on the val3 on-policy states (the three
# held-out validation pairs, real/val3/v*_*) with eval_common, pick the lowest mean hand MAE, copy it to
# net/turn_frozen/best.pt (+ choice.json, backup in ~/thesis_backup/turn_frozen/). The flop-net label
# arrays wait on this job (afterok) and read net/turn_frozen/best.pt, so it fails loudly on any error.
# Candidates: run names under results/valuenet/net (CANDIDATES env), missing best.pt files are skipped.
# Measured: eval_common ~1.7 GB RSS at 32 threads.
#SBATCH --job-name=vn_freeze
#SBATCH --partition=all
#SBATCH --cpus-per-task=32
#SBATCH --mem=16G
#SBATCH --time=06:00:00
#SBATCH --output=logs/valuenet/%x-%j.out
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
PY=${PY:-/n/fs/scratch/rb5709/envs/torch/bin/python}
export PYTHONPATH=$PWD OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK NUMBA_NUM_THREADS=$SLURM_CPUS_PER_TASK
R=$PWD/results/valuenet
N=$R/net
CANDIDATES=${CANDIDATES:-"final_multi_d256L4h8 op40_d256L4h8_b op40_d256L4h8_long op40_d256L4h8_long2"}
echo "git $(git rev-parse --short HEAD)"
models=()
for c in $CANDIDATES; do
    if [[ -f $N/$c/best.pt ]]; then models+=("$N/$c/best.pt"); else echo "skip $c (no best.pt)"; fi
done
(( ${#models[@]} > 0 )) || { echo "no candidates"; exit 1; }
outs=()
for d in "$R"/real/val3/v*_*/; do
    s=$(basename "$d" | cut -d_ -f1)
    $PY -m bombpot.experiments.valuenet.eval_common "${models[@]}" --data "$d" --out "$N/turn_freeze_eval_val3_$s.json"
    outs+=("$N/turn_freeze_eval_val3_$s.json")
done
mkdir -p "$N/turn_frozen" ~/thesis_backup/turn_frozen
$PY -I - "$N/turn_frozen" "${outs[@]}" <<'EOF'
import json, shutil, sys, time
from pathlib import Path
dest, outs = Path(sys.argv[1]), sys.argv[2:]
maes = {}
for o in outs:
    for model, r in json.load(open(o)).items():
        maes.setdefault(model, []).append(r["hand_mae"])
mean = {m: sum(v) / len(v) for m, v in maes.items() if len(v) == len(outs)}
assert mean, "no model scored on every val3 set"
win = min(mean, key=mean.get)
for m in sorted(mean, key=mean.get):
    print(f"{mean[m]:.5f}  {m}")
src = Path(win) if Path(win).is_absolute() else Path.cwd() / win
shutil.copy2(src, dest / "best.pt")
json.dump({"winner": str(src), "val3_mean_hand_mae": mean, "per_set": maes, "evals": outs,
           "frozen": time.strftime("%Y-%m-%d %H:%M")}, open(dest / "choice.json", "w"), indent=1)
print("frozen:", src)
EOF
cp "$N/turn_frozen/best.pt" "$N/turn_frozen/choice.json" "${outs[@]}" ~/thesis_backup/turn_frozen/
