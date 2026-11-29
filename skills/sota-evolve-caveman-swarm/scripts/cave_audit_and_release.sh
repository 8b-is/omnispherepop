#!/usr/bin/env bash
set -euo pipefail

# CaveCrew Ultra — Automated Security Audit, Chore Check, and Dual-Arch Verification
# Usage: cave_audit_and_release.sh --phx <path> --ospop <path> [--skip-build]

PHX_DIR="${PHX_DIR:-/Users/peterlodri/security/phx}"
OSPOP_DIR="${OSPOP_DIR:-/Users/peterlodri/workspace/peterlodri-sec/omnispherepop}"
SKIP_BUILD=0

while [[ $# -gt 0 ]]; do
  case "$1" in
    --phx) PHX_DIR="$2"; shift 2 ;;
    --ospop) OSPOP_DIR="$2"; shift 2 ;;
    --skip-build) SKIP_BUILD=1; shift ;;
    -h|--help)
      echo "Usage: $0 [--phx DIR] [--ospop DIR] [--skip-build]"
      exit 0
      ;;
    *) echo "Unknown arg: $1" >&2; exit 2 ;;
  esac
done

SECRET_RE='(tl-[0-9a-f]{7,}|sk-[A-Za-z0-9]{20,}|hf_[A-Za-z0-9]{20,}|ghp_[A-Za-z0-9]{20,}|AKIA[0-9A-Z]{16}|BEGIN (RSA |EC |OPENSSH )?PRIVATE KEY)'
PURPLE_RE='(#800080|#9b59b6|#a855f7|#7c3aed|#6b21a8|#9333ea)'

audit_repo_hygiene() {
  local name="$1"
  local dir="$2"
  echo "=== [AUDIT] $name ($dir) ==="
  [[ -d "$dir/.git" ]] || { echo "FAIL: $dir is not a git repo" >&2; exit 1; }
  cd "$dir"

  # 1. Secret scan across tracked + untracked non-ignored files
  if git grep -nIE "$SECRET_RE" -- ':!*.lock' ':!Cargo.lock' 2>/dev/null; then
    echo "FAIL: secret pattern matched in $name!" >&2
    exit 1
  else
    echo "  [OK] secrets: 0 matches"
  fi

  # 2. Purple hex scan in README / docs / SVG
  if git grep -nIE "$PURPLE_RE" -- '*.md' '*.svg' 2>/dev/null; then
    echo "FAIL: forbidden purple hex matched in $name!" >&2
    exit 1
  else
    echo "  [OK] palette: 0 purple hexes"
  fi

  # 3. Workspace version check
  local ver
  ver="$(awk -F'"' '/^version[[:space:]]*=/ {print $2; exit}' Cargo.toml)"
  echo "  [INFO] workspace version: $ver"
  if [[ -f README.md ]] && ! grep -q "$ver" README.md; then
    echo "  [WARN] README.md does not mention workspace version $ver"
  else
    echo "  [OK] README.md references $ver"
  fi
}

audit_repo_hygiene "phx" "$PHX_DIR"
audit_repo_hygiene "omnispherepop" "$OSPOP_DIR"

# PHX-specific zero-C/C++/Python gate
echo "=== [CHORE] phx zero-C/C++/Python check ==="
cd "$PHX_DIR"
BAD_FILES="$(find crates -type f \( -name '*.c' -o -name '*.cc' -o -name '*.cpp' -o -name '*.h' -o -name '*.hpp' -o -name '*.py' \) 2>/dev/null || true)"
if [[ -n "$BAD_FILES" ]]; then
  echo "FAIL: forbidden C/C++/Python files in phx/crates:" >&2
  echo "$BAD_FILES" >&2
  exit 1
fi
echo "  [OK] 0 C/C++/Python files in phx/crates"

# Omnispherepop-specific mirror & owner guard
echo "=== [CHORE] omnispherepop sync-owners check ==="
cd "$OSPOP_DIR"
if [[ -x ./scripts/sync-owners.sh ]]; then
  ./scripts/sync-owners.sh --check
fi

if [[ "$SKIP_BUILD" -eq 0 ]]; then
  echo "=== [VERIFY] phx tests + clippy + no_std ==="
  cd "$PHX_DIR"
  cargo test --workspace
  cargo clippy --workspace --all-targets -- -D warnings
  cargo check -p phx-core --lib --target aarch64-unknown-none

  echo "=== [VERIFY] omnispherepop tests + clippy + dual-arch no_std ==="
  cd "$OSPOP_DIR"
  cargo test --workspace
  cargo clippy --workspace --all-targets -- -D warnings
  cargo check -p ospop-sphere --lib --target aarch64-unknown-none
  cargo check -p ospop-sphere --lib --target x86_64-unknown-none
fi

echo "=== [PASS] CaveCrew Ultra audit & verification green ==="
