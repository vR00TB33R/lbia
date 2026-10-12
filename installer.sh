mkdir -p ~/.config/llama-vscode
mkdir -p ~/.local/bin
mkdir -p ~/.config/systemd/user

LLAMA_BIN="$(type -P llama)"
test -n "$LLAMA_BIN" || {
  echo "Cannot find the llama executable"
  exit 1
}

printf 'LLAMA_BIN=%q\n' "$LLAMA_BIN" \
  > ~/.config/llama-vscode/models.conf

# what I found to work well for my setup on an Intel I7-13700K  (16 core) + Nvidia GeForce 5070 Ti (16GB VRAM)
cat >> ~/.config/llama-vscode/models.conf <<'EOF'
COMPLETION_MODEL="bartowski/Qwen2.5-Coder-3B-GGUF:Q6_K"
CHAT_MODEL="unsloth/Qwen3.5-9B-GGUF:Q5_K_M"
EMBEDDING_MODEL="ggml-org/Nomic-Embed-Text-V2-GGUF:Q8_0"
EOF

# install the systemd service for the llama roles and the llama role
cp .local/bin/llama-role ~/.local/bin/
cp .config/systemd/user/llama@.service ~/.config/systemd/user/llama@.service
systemctl --user daemon-reload 
systemctl --user restart llama@completion
systemctl --user restart llama@chat
systemctl --user restart llama@embeddings
systemctl --user enable --now llama@completion
systemctl --user enable --now llama@chat
systemctl --user enable --now llama@embeddings