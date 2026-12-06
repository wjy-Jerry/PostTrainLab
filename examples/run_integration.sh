#!/usr/bin/env bash
set -euo pipefail
: "${MODEL_DIR:?Set the path to the frozen base snapshot}"
: "${ADAPTER_DIR:?Set the path to the trained LoRA adapter}"
: "${MODELSERVE_DIR:?Set the path to the ModelServe checkout}"
: "${AGENTFORGE_DIR:?Set the path to the AgentForge checkout}"
: "${AGENTGUARD_DIR:?Set the path to the AgentGuard checkout}"
python_bin=${PYTHON_BIN:-python}
output=${OUTPUT_DIR:-runtime/integration}
mkdir -p "$output"
output=$(realpath "$output")
export PYTHONPATH="${PYTHONPATH:+$PYTHONPATH:}$PWD:$MODELSERVE_DIR"
export PYTHONDONTWRITEBYTECODE=1
export NO_PROXY="127.0.0.1,localhost"
export no_proxy="$NO_PROXY"
gateway_port=${GATEWAY_PORT:-18190}
backend_port=${BACKEND_PORT:-18191}
gateway="http://127.0.0.1:$gateway_port"
backend="http://127.0.0.1:$backend_port"
"$python_bin" - "$output" "$backend" "$MODELSERVE_DIR" "$AGENTFORGE_DIR" "$AGENTGUARD_DIR" <<'PY'
import json
from pathlib import Path
import subprocess
import sys

output, backend, *sources = sys.argv[1:]
revisions = {
    name: subprocess.check_output(["git", "-C", source, "rev-parse", "HEAD"], text=True).strip()
    for name, source in zip(("ModelServe", "AgentForge", "AgentGuard"), sources, strict=True)
}
(Path(output) / "checkout-revisions.json").write_text(json.dumps(revisions, indent=2) + "\n")
for variant in ("base", "sft"):
    alias = {"revision": "qwen2.5-0.5b-posttrainlab-" + variant,
             "concurrency": 1, "queue": 4, "max_output": 256,
             "endpoints": [{"base_url": backend, "model": "posttrain-local", "kind": "transformers"}]}
    config = {"db": str(Path(output) / (variant + ".sqlite")), "models": {"posttrain-local": alias}}
    (Path(output) / (variant + "-gateway.json")).write_text(json.dumps(config))
PY
backend_pid=
gateway_pid=
cleanup() {
  if [ -n "$gateway_pid" ]; then
    kill "$gateway_pid" 2>/dev/null || true
    wait "$gateway_pid" 2>/dev/null || true
    gateway_pid=
  fi
  if [ -n "$backend_pid" ]; then
    kill "$backend_pid" 2>/dev/null || true
    wait "$backend_pid" 2>/dev/null || true
    backend_pid=
  fi
}
trap cleanup EXIT
wait_http() {
  for ((attempt=0; attempt<60; attempt++)); do
    if ! kill -0 "$2" 2>/dev/null; then return 1; fi
    if curl --noproxy '*' -fsS "$1" > "$3" 2>/dev/null; then return 0; fi
    sleep 1
  done
  return 1
}
for variant in base sft; do
  options=()
  if [[ "$variant" = sft ]]; then options=(--adapter "$ADAPTER_DIR"); fi
  "$python_bin" -m posttrainlab.cli serve --model "$MODEL_DIR" --port "$backend_port" "${options[@]}" \
    > "$output/$variant-backend.log" 2>&1 &
  backend_pid=$!
  wait_http "$backend/health" "$backend_pid" "$output/$variant-health.json"
  "$python_bin" -m modelserve.cli serve --config "$output/$variant-gateway.json" --port "$gateway_port" \
    > "$output/$variant-gateway.log" 2>&1 &
  gateway_pid=$!
  wait_http "$gateway/readyz" "$gateway_pid" "$output/$variant-gateway-health.json"
  "$python_bin" -m examples.stream_profile --url "$gateway" --output "$output/$variant-streaming.json"
  curl --noproxy '*' -fsS "$backend/health" > "$output/$variant-health-after-profile.json"
  if [[ "$variant" = sft ]]; then
    "$python_bin" -m examples.agent_demo --forge "$AGENTFORGE_DIR" --guard "$AGENTGUARD_DIR" \
      --gateway "$gateway" --output "$output/agent-execution.json"
  fi
  cleanup
done
