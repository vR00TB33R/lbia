#!/bin/bash
set -euo pipefail

journalctl --user -u llama@chat -n 80 --no-pager
journalctl --user -u llama@completion -n 80 --no-pager
journalctl --user -u llama@embeddings -n 80 --no-pager

for port in 8010 8012 9931; do
  echo "Checking port $port"
  curl --fail --silent --show-error \
    "http://127.0.0.1:$port/health"
  echo
done

nvidia-smi