#!/usr/bin/env bash
set -euo pipefail

# Triangle of Elders — Parallel Dev-Time Council
# Consults DeepSeek-V4.1-Flash (AMD Token Lab) + Nemotron (NVIDIA NIM) in parallel.
# STRICTLY DEV-TIME ONLY — never shipped in end-user runtimes.

TOPIC=""
CONTEXT=""
AMD_MODEL="${AMD_ELDERS_MODEL:-DeepSeek-V4.1-Flash}"
NV_MODEL="${NVIDIA_ELDERS_MODEL:-nvidia/nemotron-3.5-lightning-30b-a3b}"
OUT_DIR=""

while [[ $# -gt 0 ]]; do
  case "$1" in
    --topic)   TOPIC="$2"; shift 2 ;;
    --context) CONTEXT="$2"; shift 2 ;;
    --amd-model) AMD_MODEL="$2"; shift 2 ;;
    --nv-model)  NV_MODEL="$2"; shift 2 ;;
    --out-dir) OUT_DIR="$2"; shift 2 ;;
    -h|--help)
      echo "Usage: $0 --topic TEXT [--context TEXT] [--amd-model M] [--nv-model M] [--out-dir DIR]"
      exit 0
      ;;
    *) echo "Unknown arg: $1" >&2; exit 2 ;;
  esac
done

[[ -n "$TOPIC" ]] || { echo "FAIL: --topic required" >&2; exit 2; }

TMP_DIR="${OUT_DIR:-$(mktemp -d)}"
mkdir -p "$TMP_DIR"

AMD_KEY="${AMD_TOKENLAB_API_KEY:-}"
if [[ -z "$AMD_KEY" && -f "$HOME/.config/amd-tokenlab/api_key" ]]; then
  AMD_KEY="$(tr -d '\r\n"' < "$HOME/.config/amd-tokenlab/api_key")"
fi

NV_KEY="${NVIDIA_API_KEY:-}"
if [[ -z "$NV_KEY" && -f "$HOME/.config/nvidia-nim/api_key" ]]; then
  NV_KEY="$(tr -d '\r\n"' < "$HOME/.config/nvidia-nim/api_key")"
fi

run_elder() {
  local name="$1" url="$2" model="$3" key="$4" role="$5" out="$6"
  if [[ -z "$key" ]]; then
    printf '[%s] SKIPPED: API key not configured\n' "$name" > "$out"
    return 0
  fi
  local payload
  payload="$(python3 -c '
import json, sys
model, role, topic, ctx = sys.argv[1:5]
print(json.dumps({
  "model": model,
  "max_tokens": 900,
  "temperature": 0.2,
  "messages": [
    {"role": "system", "content": role},
    {"role": "user", "content": f"Topic: {topic}\nContext: {ctx}\nReply in <=6 terse bullet points. Zero fluff."}
  ]
}))
' "$model" "$role" "$TOPIC" "$CONTEXT")"

  local raw
  if raw="$(printf 'header = "Authorization: Bearer %s"\n' "$key" | curl -fsS -m 35 --config - -H 'Content-Type: application/json' -d "$payload" "$url" 2>"$out.err")"; then
    python3 -c '
import json, sys
d = json.loads(sys.stdin.read())
m = d.get("choices",[{}])[0].get("message",{})
txt = (m.get("content") or m.get("reasoning_content") or "").strip()
print(txt or "(empty response)")
' <<< "$raw" > "$out"
  else
    printf '[%s] ERROR: request failed (%s)\n' "$name" "$(head -c 160 "$out.err" 2>/dev/null || echo timeout)" > "$out"
  fi
}

run_elder "AMD/DeepSeek-Flash" \
  "${AMD_TOKENLAB_URL:-https://api.tokenlab.amd.com/v1/chat/completions}" \
  "$AMD_MODEL" "$AMD_KEY" \
  "You are Elder 1 (DeepSeek-V4.1-Flash) in the Triangle of Elders. Focus on fast, concrete SWE implementation, UX craft, and edge cases." \
  "$TMP_DIR/elder_amd.txt" &
PID_AMD=$!

run_elder "NVIDIA/Nemotron" \
  "${NVIDIA_NIM_URL:-https://integrate.api.nvidia.com/v1/chat/completions}" \
  "$NV_MODEL" "$NV_KEY" \
  "You are Elder 2 (Nemotron) in the Triangle of Elders. Focus on invariants, zero-float correctness, concurrency/security audits, and blind spots." \
  "$TMP_DIR/elder_nv.txt" &
PID_NV=$!

wait "$PID_AMD" "$PID_NV"

echo "=== TRIANGLE OF ELDERS COUNCIL ==="
echo "Topic: $TOPIC"
echo ""
echo "--- ELDER 1: DeepSeek-V4.1-Flash (AMD Token Lab) ---"
cat "$TMP_DIR/elder_amd.txt"
echo ""
echo "--- ELDER 2: Nemotron (NVIDIA NIM) ---"
cat "$TMP_DIR/elder_nv.txt"
echo ""
echo "--- APEX: Antigravity Lead synthesizes & dispatches CaveCrew ---"

if [[ -z "$OUT_DIR" ]]; then
  rm -rf "$TMP_DIR"
fi
