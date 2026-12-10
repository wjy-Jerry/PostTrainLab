#!/usr/bin/env bash
set -euo pipefail
if [[ $# != 2 ]]; then
    echo "Usage: bash scripts/reproduce_online.sh INPUT_DIR RUN_DIR" >&2
    exit 2
fi
inputs=$(realpath "$1")
out=$(realpath -m "$2")
repo=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
cd "$repo"
mkdir -p "$out"
export TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS="${OMP_NUM_THREADS:-4}"
base="$inputs/smollm"
prefs="$inputs/hh"
run() {
    local name=$1 stage=$2
    shift 2
    python -u -m posttrainlab.online "$stage" --model "$base" --output "$out/$name" "$@"
}
python -m posttrainlab.online gpu-check --output "$out/gpu-check.json"
python -m posttrainlab.online audit --output "$out/legacy-audit.json"
run rm17 reward --preferences "$prefs"
run sft17 sft --preferences "$prefs"
adapter="$out/sft17/adapter"
reward="$out/rm17/reward.pt"
run ppo17 ppo --preferences "$prefs" --adapter "$adapter" --reward "$reward"
run grpo17 grpo --adapter "$adapter"
run dpo17 dpo --preferences "$prefs" --adapter "$adapter"
run eval-base evaluate --preferences "$prefs" --reward "$reward"
run eval-sft17 evaluate --preferences "$prefs" --adapter "$adapter" --reward "$reward" --label best-of-four
for method in dpo17 ppo17 grpo17; do
    run "eval-$method" evaluate --preferences "$prefs" --adapter "$out/$method/adapter" --reward "$reward"
    for domain in task helpfulness; do
        python -m posttrainlab.online compare --against "$out/eval-sft17/$domain.jsonl" \
            --candidate "$out/eval-$method/$domain.jsonl" --output "$out/compare-$method-$domain.json"
    done
done
