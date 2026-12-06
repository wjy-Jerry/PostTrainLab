#!/usr/bin/env bash
set -euo pipefail
target=${1:-runtime/ifeval}
src=https://raw.githubusercontent.com/google-research/google-research/e6890f85757dd84e27ca6df2dd30651dafad28e0/instruction_following_eval
mkdir -p "$target/instruction_following_eval/data"
for item in evaluation_lib.py instructions.py instructions_registry.py instructions_util.py data/input_data.jsonl; do
  curl --fail --location --retry 2 "$src/$item" -o "$target/instruction_following_eval/$item"
done
printf '%s  %s\n' '67ffeee0fcb87c317c5b08a2de85557b4a7e96ada6178aa645b4954fe4b53d49' \
  "$target/instruction_following_eval/data/input_data.jsonl" | sha256sum -c -
