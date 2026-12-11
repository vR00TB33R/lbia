# Always-on llama.cpp servers

Up to three llama.cpp servers that start with your login session, as systemd user services
(Linux only). They fit [llama-vscode](https://github.com/ggml-org/llama.vscode) (completion and
chat) and any app that speaks the OpenAI API.

| Service | Default port | Job | Default model |
|---|---|---|---|
| `llama@completion` | 8012 | Tab completion (fill-in-the-middle) | Qwen2.5-Coder-3B Q6_K |
| `llama@chat` | 9931 | Chat and agents | Gemma 4 26B-A4B IQ4_XS |
| `llama@embeddings` | 8010 | Embeddings, on the CPU | Nomic Embed Text v2 Q8_0 |

The default models suit a 16 GB GPU. The chat model is a mixture-of-experts model that llama.cpp
fits automatically (`--fit on`) into the GPU memory completion leaves free; the rest of its
experts stay in system RAM. Chat therefore starts after completion and waits for it to answer.
It leaves 2 GiB of GPU memory free (`--fit-target 2048` in [`llama-role`](llama-role)) for the
desktop and other apps; with less, the compositor or lock screen can fail to allocate and go blank.

## Install

```bash
serve/install.sh                  # all three; or name the roles you want: serve/install.sh chat
serve/status.sh                   # running? answering? (-v adds recent log lines)
```

`install.sh` finds llama.cpp the way `lbia` does (`llama-server`, then `llama serve`); set
`LLAMA_SERVER` to use another command. It enables and restarts the services it installs.

User services run while you are logged in. To keep them running after you log out (on a
headless machine, for example), run `loginctl enable-linger` once.

## Configure

Everything specific to your machine is in `~/.config/lbia/models.conf` (see
[`models.conf.example`](models.conf.example)): the models, the ports, and extra llama.cpp flags
per role, such as CPU thread counts. After editing:

```bash
systemctl --user restart llama@chat   # or completion / embeddings
```

Use `lbia` to compare candidate models before switching. The flags common to every machine
are in `llama-role`; after changing it, run `install.sh` again to copy it into place.

![llama.cpp web UI](llama-webui.png)
