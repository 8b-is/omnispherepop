#!/usr/bin/env sh
# One-liner installer for Omnispherepop (`ospop` + `ospop-mcp`).
# Usage:
#   curl -fsSL https://raw.githubusercontent.com/8b-is/omnispherepop/main/scripts/install.sh | sh
#   curl -fsSL https://raw.githubusercontent.com/8b-is/omnispherepop/main/scripts/install.sh | OSPOP_VERSION=v1.3.0 sh
set -eu

REPO="${OSPOP_REPO:-8b-is/omnispherepop}"
INSTALL_DIR="${OSPOP_INSTALL_DIR:-$HOME/.local/bin}"
VERSION="${OSPOP_VERSION:-latest}"

log() { printf '[ospop-install] %s\n' "$*"; }
die() { printf '[ospop-install] error: %s\n' "$*" >&2; exit 1; }

OS="$(uname -s | tr '[:upper:]' '[:lower:]')"
ARCH="$(uname -m)"

case "$OS" in
  darwin) TARGET_OS="apple-darwin" ;;
  linux)  TARGET_OS="unknown-linux-gnu" ;;
  *)      TARGET_OS="" ;;
esac

case "$ARCH" in
  arm64|aarch64) TARGET_ARCH="aarch64" ;;
  x86_64|amd64)  TARGET_ARCH="x86_64" ;;
  *)             TARGET_ARCH="" ;;
esac

mkdir -p "$INSTALL_DIR"

installed_prebuilt=0
if [ -n "$TARGET_OS" ] && [ -n "$TARGET_ARCH" ] && command -v curl >/dev/null 2>&1; then
  TRIPLE="${TARGET_ARCH}-${TARGET_OS}"
  if [ "$VERSION" = "latest" ]; then
    BASE_URL="https://github.com/${REPO}/releases/latest/download"
  else
    BASE_URL="https://github.com/${REPO}/releases/download/${VERSION}"
  fi
  ARCHIVE="ospop-${TRIPLE}.tar.gz"
  TMP_DIR="$(mktemp -d)"
  trap 'rm -rf "$TMP_DIR"' EXIT
  log "Checking prebuilt release binary (${ARCHIVE})..."
  if curl -fsSL "${BASE_URL}/${ARCHIVE}" -o "${TMP_DIR}/${ARCHIVE}" 2>/dev/null; then
    tar -xzf "${TMP_DIR}/${ARCHIVE}" -C "$TMP_DIR"
    for bin in ospop ospop-mcp; do
      found="$(find "$TMP_DIR" -type f -name "$bin" | head -n 1 || true)"
      if [ -n "$found" ]; then
        install -m 0755 "$found" "${INSTALL_DIR}/${bin}"
        installed_prebuilt=1
      fi
    done
  fi
fi

if [ "$installed_prebuilt" -eq 0 ]; then
  command -v cargo >/dev/null 2>&1 || die "No prebuilt archive found for ${OS}/${ARCH} and 'cargo' is not installed. Install Rust (https://rustup.rs) and re-run."
  log "Building ospop + ospop-mcp from source via cargo (Rust 1.78+ required)..."
  cargo install --git "https://github.com/${REPO}" --bin ospop --bin ospop-mcp --root "${INSTALL_DIR%/bin}" --force
fi

log "Installed to ${INSTALL_DIR}:"
"${INSTALL_DIR}/ospop" --version || true

case ":$PATH:" in
  *":${INSTALL_DIR}:"*) ;;
  *)
    log "Add ${INSTALL_DIR} to your PATH:"
    printf '  export PATH="%s:$PATH"\n' "$INSTALL_DIR"
    ;;
esac

log "Try it now:"
printf '  ospop inspect\n'
printf '  ospop quantize --group-size 128 --hadamard --eli5\n'
printf '  ospop dwm --tensor layer.weight --alpha 0.6 --eli5\n'
printf '  ospop learn wp.ternary\n'
