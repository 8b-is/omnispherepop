#!/usr/bin/env bash
set -euo pipefail

# CaveCrew Ultra — Dev-Time Free Inference Offload (AMD Token Lab + NVIDIA Developer NIM)
# STRICTLY FOR DEVELOPMENT / CODEGEN / AUDIT / DISTILLATION — NEVER shipped in end-user kin runtime!
#
# Usage:
#   dev_bg_worker.sh --provider amd    --model DeepSeek-V4.1-Flash --task "..." [--out FILE]
#   dev_bg_worker.sh --provider nvidia --model meta/llama-3.3-70b-instruct --task "..." [--out FILE]

PROVIDER="${DEV_WORKER_PROVIDER:-amd}"
MODEL=""
TASK=""
OUT_FILE=""

while [[ $# -gt 0 ]]; do
  case "$1" in
    --provider) PROVIDER="$2"; shift 2 ;;
    --model)    MODEL="$2"; shift 2 ;;
    --task)     TASK="$2"; shift 2 ;;
    --out)      OUT_FILE="$2"; shift 2 ;;
    -h|--help)
      echo "Usage: $0 [--provider amd|nvidia] [--model MODEL] --task PROMPT [--out FILE]"
      exit 0
      ;;
    *) echo "Unknown arg: $1" >&2; exit 2 ;;
  esac
done

[[ -n "$TASK" ]] || { echo "FAIL: --task required" >&2; exit 2; }

case "$PROVIDER" in
  amd)
    API_URL="${AMD_TOKENLAB_URL:-https://api.tokenlab.amd.com/v1/chat/completions}"
    MODEL="${MODEL:-DeepSeek-V4.1-Flash}"
    KEY="${AMD_TOKENLAB_API_KEY:-}"
    if [[ -z "$KEY" && -f "$HOME/.config/amd-tokenlab/api_key" ]]; then
      KEY="$(tr -d '\r\n"' < "$HOME/.config/amd-tokenlab/api_key")"
    fi
    [[ -n "$KEY" ]] || { echo "FAIL: AMD key missing (~/.config/amd-tokenlab/api_key)" >&2; exit 1; }
    ;;
  nvidia)
    API_URL="${NVIDIA_NIM_URL:-https://integrate.api.nvidia.com/v1/chat/completions}"
    MODEL="${MODEL:-meta/llama-3.3-70b-instruct}"
    KEY="${NVIDIA_API_KEY:-}"
    if [[ -z "$KEY" && -f "$HOME/.config/nvidia-nim/api_key" ]]; then
      KEY="$(tr -d '\r\n"' < "$HOME/.config/nvidia-nim/api_key")"
    fi
    [[ -n "$KEY" ]] || { echo "FAIL: NVIDIA key missing (set NVIDIA_API_KEY or ~/.config/nvidia-nim/api_key)" >&2; exit 1; }
    ;;
  *)
    echo "FAIL: unknown --provider '$PROVIDER' (use amd or nvidia)" >&2
    exit 2
    ;;
esac

json_esc() {
  printf '%s' "$1" | awk 'BEGIN{ORS=""} {gsub(/\\/,"\\\\"); gsub(/"/,"\\\""); gsub(/\t/,"\\t"); if(NR>1) printf "\\n"; printf "%s",$0}'
}

PAYLOAD="{\"model\":\"$(json_esc "$MODEL")\",\"max_tokens\":600,\"messages\":[{\"role\":\"system\",\"content\":\"Caveman-Ultra dev background worker. Terse, exact, zero fluff.\"},{\"role\":\"user\",\"content\":\"$(json_esc "$TASK")\"}]}"
RESP="$(printf 'header = "Authorization: Bearer %s"\n' "$KEY" | curl -fsS -m 30 --config - -H 'Content-Type: application/json' -d "$PAYLOAD" "$API_URL")"

if [[ -n "$OUT_FILE" ]]; then
  printf '%s\n' "$RESP" > "$OUT_FILE"
  echo "OK: dev worker ($PROVIDER/$MODEL) -> $OUT_FILE"
else
  printf '%s\n' "$RESP"
fi
