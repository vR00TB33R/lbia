#!/usr/bin/env bash
# Install the `lbia` command with uv, and Tab completion for bash, zsh and fish.
#   ./install.sh               install, or update to this source folder
#   ./install.sh --uninstall   remove lbia and its completion (saved runs are kept)
set -euo pipefail

here="$(cd "$(dirname "$(readlink -f "$0")")" && pwd)"
data="${XDG_DATA_HOME:-$HOME/.local/share}"
config="${XDG_CONFIG_HOME:-$HOME/.config}"
bash_completion="${BASH_COMPLETION_USER_DIR:-$data/bash-completion}/completions/lbia"
zsh_completion="$data/zsh/site-functions/_lbia"
fish_completion="$config/fish/completions/lbia.fish"

if ! command -v uv >/dev/null; then
  cat >&2 <<'EOF'
lbia installs with uv, which was not found. Install it, then run this again:
  https://docs.astral.sh/uv/getting-started/installation/
  (Arch: sudo pacman -S uv   macOS: brew install uv   others: see the link)
EOF
  exit 1
fi

case "${1:-}" in
  "") ;;
  --uninstall)
    uv tool uninstall lbia || true
    rm -f "$bash_completion" "$zsh_completion" "$fish_completion"
    echo "Removed lbia and its completion. Saved runs are kept in ${LBIA_RESULTS:-$data/lbia/results}."
    exit 0
    ;;
  *)
    echo "Usage: $0 [--uninstall]" >&2
    exit 2
    ;;
esac

# uv tool install ignores lock files, so pass the versions in uv.lock as constraints: everyone
# gets the same benchmark code, and so comparable scores. uv also fetches Python 3.11+ if needed.
constraints="$(mktemp)"
trap 'rm -f "$constraints"' EXIT
uv export --project "$here" --frozen --no-hashes --no-emit-project --quiet --output-file "$constraints"
uv tool install --reinstall --constraints "$constraints" "$here"

bin="$(uv tool dir --bin)"
lbia="$bin/lbia"

install_completion() {  # SHELL FILE
  command -v "$1" >/dev/null || return 0
  mkdir -p "$(dirname "$2")"
  "$lbia" completion "$1" > "$2"
  echo "Tab completion for $1: $2"
}
install_completion bash "$bash_completion"
install_completion zsh "$zsh_completion"
install_completion fish "$fish_completion"

echo
echo "Installed $("$lbia" --version) at $lbia"
echo "Runs are saved in ${LBIA_RESULTS:-$data/lbia/results} (set LBIA_RESULTS to change it)."
case ":$PATH:" in
  *":$bin:"*) ;;
  *) echo "Note: $bin is not on your PATH. Run: uv tool update-shell" ;;
esac
if command -v zsh >/dev/null; then
  echo "zsh: if Tab does not complete lbia, add this before compinit in ~/.zshrc: fpath+=($(dirname "$zsh_completion"))"
fi
echo "Open a new terminal for Tab completion, then try: lbia doctor"
