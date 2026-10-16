# LLAMA CPP: vROOTB33R

This project provides a benchmarking infrastructure for local LLM (Large Language Model) servers, specifically designed to integrate with the [llama-vscode](https://github.com/ggml-org/llama-vscode) extension.

Why of course the chat feature also works with the web interface... win win!

![llamma-cpp-web-ui](media/image.png)

## Project Overview

The goal of this project is to:
- **Benchmark LLM performance** locally using the llama.cpp server
- **Automate model serving** via systemd services with dedicated roles (completion, chat, embeddings)
- **Integrate with VS Code** through the llama-vscode extension's configuration system
- **Provide tools** for running benchmarks and summarizing results so other users can break free from the __chains of tokenization__!

## Directory Structure

```
.
├── README.md                 # This file
├── installer.sh              # Main installer script
├── status.sh                 # Check service and port health
├── bench-api.py              # Benchmark API against models
├── summarize.py              # Summarize benchmark results
├── .env                      # Bench environment file
├── .local/
│   └── bin/
│       └── llama-role        # Script to run llama server with specific model
├── .config/
│   └── systemd/user/
│       └── llama@.service    # Systemd service template
├── cases/                    # Benchmark test cases (JSONL files)
└── results/                  # Benchmark results (generated)
```

## Quick Start

### Prerequisites

1. **llama binary**: The [llama.cpp](https://github.com/ggml-org/llama.cpp) executable must be installed and available in your PATH
2. **systemd**: User-level systemd must be running on your system

### Installation

Run the installer script to set up everything:

```bash
./installer.sh
```

> Or of course you can follow the installer on your own

1. **Create configuration file** at `~/.config/llama-vscode/models.conf` with:
   - `LLAMA_BIN`: Path to the llama executable
   - `COMPLETION_MODEL`: Model for code completion tasks
   - `CHAT_MODEL`: Model for chat interactions
   - `EMBEDDING_MODEL`: Model for text embeddings

2. **Install the `llama-role` helper script** to `~/.local/bin/llama-role`

3. **Set up systemd services** for three roles:
   - `llama@completion` - Code completion server (port 8012)
   - `llama@chat` - Chat model server (port 9931)
   - `llama@embeddings` - Embedding model server (port 8010)

4. **Enable and start services** automatically

## Systemd Services

The installer creates three systemd services that run llama.cpp servers on different ports:

### Service Details

| Role | Service | Port | Purpose |
|------|---------|------|---------|
| completion | `llama@completion` | 8012 | Code completion with Qwen2.5-Coder |
| chat | `llama@chat` | 9931 | Chat interactions with Qwen3.5 |
| embeddings | `llama@embeddings` | 8010 | Text embeddings with Nomic-Embed-Text |

### Service Configuration

Each service is configured via `~/.config/llama-vscode/models.conf`:

```bash
# Example configuration
COMPLETION_MODEL="bartowski/Qwen2.5-Coder-3B-GGUF:Q6_K"
CHAT_MODEL="unsloth/Qwen3.5-9B-GGUF:Q5_K_M"
EMBEDDING_MODEL="ggml-org/Nomic-Embed-Text-V2-GGUF:Q8_0"
```

### Service Management

```bash
# Check service status
journalctl --user -u llama@chat -n 80
journalctl --user -u llama@completion -n 80
journalctl --user -u llama@embeddings -n 80

# Check ports and health
./status.sh

# Start/stop/restart specific service
systemctl --user start llama@completion
systemctl --user stop llama@completion
systemctl --user restart llama@completion

# Enable services on boot
systemctl --user enable --now llama@completion
systemctl --user disable llama@completion
```

## Integration with llama-vscode

The project integrates with llama-vscode through the `models.conf` configuration file:

### Configuration File Location

`~/.config/llama-vscode/models.conf`

This file is automatically created by the installer and is read by the llama-vscode extension to know:
- Which models to use for different tasks
- The path to the llama binary

### VS Code Extension Features

When llama-vscode detects the `models.conf` file, it will:
1. **Auto-configure models** based on the configuration
2. **Use the llama-role helper** to start servers with appropriate models
3. **Manage server instances** for completion, chat, and embeddings tasks

### Customizing Models

To change which models are used:

1. Edit `~/.config/llama-vscode/models.conf`:
   ```bash
   nano ~/.config/llama-vscode/models.conf
   ```

2. Update model paths and parameters:
   ```bash
   # Change completion model
   COMPLETION_MODEL="your-model-path:quantization"
   
   # Change chat model
   CHAT_MODEL="your-chat-model:quantization"
   
   # Change embedding model
   EMBEDDING_MODEL="your-embedding-model:quantization"
   ```

3. Restart the affected services:
   ```bash
   systemctl --user restart llama@completion
   systemctl --user restart llama@chat
   systemctl --user restart llama@embeddings
   ```

## Benchmarking

The project includes tools to benchmark model performance on your own hardware:

### Running Benchmarks

```bash
python3 bench-api.py --base http://127.0.0.1 --model <model-name> <other-args>
```

### Summarizing Results

```bash
python3 summarize.py <results-file.jsonl>
```

### Bench Environment File

> You can also source the environment file `source .env` and then run `bench_candidate`. For example, comparing 4 bit and 6 bit quantization:

```
bench_candidate \
  "unsloth/Qwen3.5-9B-GGUF:Q4_K_M" \
  "chat-9b-q4-isolated" \
  chat gpu

bench_candidate \
  "unsloth/Qwen3.5-9B-GGUF:Q6_K" \
  "chat-9b-q6-isolated" \
  chat gpu
```

### Result Files

Benchmark results are stored as JSONL files in the `cases/` directory:
- `chat.jsonl` - Chat benchmark results
- `completion.jsonl` - Completion benchmark results
- `embeddings.jsonl` - Embedding benchmark results
- `tools.jsonl` - Tool usage benchmark results
- `embeddings-gemma.jsonl` - Gemma-specific embedding results
- `embeddings-nomic.jsonl` - Nomic-specific embedding results

## Configuration Examples

### Different Quantization Levels

```bash
# Higher quality models
COMPLETION_MODEL="bartowski/Qwen2.5-Coder-3B-GGUF:Q8_0"
CHAT_MODEL="unsloth/Qwen3.5-9B-GGUF:Q6_K"

# Smaller, faster models
COMPLETION_MODEL="bartowski/Qwen2.5-Coder-3B-GGUF:Q4_K"
CHAT_MODEL="unsloth/Qwen3.5-9B-GGUF:Q4_K_M"
```

### Different Hardware Configurations

The example configuration is optimized for:
- **CPU**: Intel i7-13700K (16 cores)
- **GPU**: NVIDIA GeForce RTX 5070 Ti (16GB VRAM)

Adjust parameters (`-ngl`, `-t`, `-b`) based on your hardware.

## License

This project is provided for personal use and benchmarking purposes.

## Contributing

Feel free to submit issues or pull requests to improve my benchmarking infrastructure.
