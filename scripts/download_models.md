# Downloading Gemma GGUF models

`swarm-bench` works with any GGUF you can point `llama-cpp-python` at. The smallest
useful Gemmas (highest swarm density) are listed first.

## Recommended set

| Name | Approx. size (Q4_K_M) | Notes |
|---|---|---|
| `gemma-3-270m` | ~250 MB | Smallest — best swarm density |
| `gemma-3-1b-it` | ~750 MB | Instruction-tuned 1B baseline |
| `gemma-2-2b-it` | ~1.6 GB | Quality reference, lower density |

## Option A — Hugging Face CLI

```bash
pip install -U "huggingface_hub[cli]"
huggingface-cli login  # only needed for gated repos

mkdir -p /models

huggingface-cli download \
  google/gemma-3-270m-it-qat-q4_0-gguf \
  gemma-3-270m-it-q4_0.gguf \
  --local-dir /models --local-dir-use-symlinks False

huggingface-cli download \
  bartowski/gemma-3-1b-it-GGUF \
  gemma-3-1b-it-Q4_K_M.gguf \
  --local-dir /models --local-dir-use-symlinks False
```

Then update `config.yaml` / `models.yaml` so `model_path` matches what you downloaded.

## Option B — Ollama

```bash
curl -fsSL https://ollama.com/install.sh | sh
ollama pull gemma3:270m
ollama pull gemma3:1b
```

Set `backend: ollama` and `model_name: "gemma3:270m"` in `config.yaml`.

## Sanity check

```bash
python -m src.main list-gpus
python -m src.main benchmark --config config.yaml --override 'swarm.workers=[1]'
```
