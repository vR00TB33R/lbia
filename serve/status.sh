#!/bin/bash
# Is each always-on server running and answering? Add -v for recent log lines.
conf="${XDG_CONFIG_HOME:-$HOME/.config}/lbia/models.conf"
# shellcheck source=/dev/null
[[ -f "$conf" ]] && source "$conf"

for role_port in "completion:${COMPLETION_PORT:-8012}" "chat:${CHAT_PORT:-9931}" "embeddings:${EMBEDDING_PORT:-8010}"; do
  role="${role_port%%:*}" port="${role_port##*:}"
  state="$(systemctl --user is-active "llama@$role" 2>/dev/null || true)"
  health="$(curl --silent --max-time 3 "http://127.0.0.1:$port/health" || echo 'no answer')"
  printf '%-11s %-9s :%s  %s\n' "$role" "$state" "$port" "$health"
  [[ "${1:-}" == "-v" ]] && journalctl --user -u "llama@$role" -n 20 --no-pager
done
command -v nvidia-smi >/dev/null && nvidia-smi --query-gpu=name,memory.used,memory.total --format=csv,noheader
exit 0
