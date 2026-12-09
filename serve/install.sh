#!/bin/bash
# Install always-on llama.cpp servers as systemd user services:
#   serve/install.sh                    completion, chat and embeddings
#   serve/install.sh chat embeddings    only these roles
# Safe to re-run: an existing ~/.config/lbia/models.conf is kept.
set -euo pipefail
cd "$(dirname "$0")"

config_home="${XDG_CONFIG_HOME:-$HOME/.config}"
conf="$config_home/lbia/models.conf"
units="$config_home/systemd/user"

roles=("$@")
[[ ${#roles[@]} -gt 0 ]] || roles=(completion chat embeddings)
for role in "${roles[@]}"; do
  [[ "$role" =~ ^(completion|chat|embeddings)$ ]] || { echo "Unknown role: $role (completion, chat or embeddings)" >&2; exit 2; }
done

# The server command, the way bench finds it: $LLAMA_SERVER, llama-server, or `llama serve`.
if [[ -n "${LLAMA_SERVER:-}" ]]; then
  server="$LLAMA_SERVER"
elif path="$(command -v llama-server)"; then
  printf -v server '%q' "$path"
elif path="$(command -v llama)" || { path="$HOME/.local/bin/llama"; [[ -x "$path" ]]; }; then
  printf -v server '%q serve' "$path"
else
  echo "llama.cpp not found: install it, or run LLAMA_SERVER=/path/to/llama-server $0" >&2
  exit 1
fi

mkdir -p "$(dirname "$conf")" "$HOME/.local/bin" "$units/llama@chat.service.d"

if [[ -f "$conf" ]]; then
  echo "Keeping your $conf"
else
  while IFS= read -r line; do
    if [[ "$line" == LLAMA_SERVER=* ]]; then printf 'LLAMA_SERVER=%q\n' "$server"; else printf '%s\n' "$line"; fi
  done < models.conf.example > "$conf"
  echo "Wrote $conf (edit it to choose models, ports and flags for your machine)"
fi

install -m 755 llama-role "$HOME/.local/bin/llama-role"
install -m 644 systemd/llama@.service "$units/llama@.service"
install -m 644 'systemd/llama@chat.service.d/after-completion.conf' "$units/llama@chat.service.d/"

systemctl --user daemon-reload
for role in "${roles[@]}"; do
  systemctl --user enable "llama@$role"
  systemctl --user restart "llama@$role"
done

echo "Installed ${roles[*]}. Check them with: $(pwd)/status.sh"
echo "They run while you are logged in. To keep them running after logout: loginctl enable-linger"
