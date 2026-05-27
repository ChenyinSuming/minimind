# MiniMind Agent Memory

## Project Context

- Workspace root: `/Users/zxmac/minimind-master`.
- User is using the conda environment `minimind` and has already installed project dependencies.
- This directory is a git repository on branch `main`, with `origin` set to `https://github.com/ChenyinSuming/minimind.git`.
- The user is a beginner in LLMs and is using MiniMind to learn mainstream LLM architecture, training stages, and inference/agent workflows from concrete code.
- The user's Obsidian knowledge base is at `/Users/zxmac/Library/Mobile Documents/iCloud~md~obsidian/Documents/work`. When the user asks for durable learning notes, create or update files in that vault rather than leaving important summaries only in chat.

## Repository Shape

- `README.md`: primary Chinese project guide. Read this first for the official workflow and current defaults.
- `README_en.md`: English mirror.
- `model/model_minimind.py`: core MiniMind decoder-only Transformer implementation.
- `model/model_lora.py`: native LoRA implementation and merge/save helpers.
- `dataset/lm_dataset.py`: dataset classes for pretrain, SFT, DPO, RLAIF, and Agent RL.
- `trainer/`: training entrypoints.
  - `train_pretrain.py`: next-token pretraining.
  - `train_full_sft.py`: full-parameter supervised fine-tuning.
  - `train_lora.py`: LoRA fine-tuning.
  - `train_dpo.py`: preference optimization with DPO.
  - `train_ppo.py`, `train_grpo.py`: RLAIF/RL training examples.
  - `train_agent.py`: Agentic RL with multi-turn tool-use rollout.
  - `train_distillation.py`: distillation.
  - `train_tokenizer.py`: tokenizer training example, but avoid retraining tokenizer for normal learning unless explicitly requested.
- `eval_llm.py`: CLI inference for either native PyTorch weights in `out/` or a Transformers-format model folder such as `minimind-3/`.
- `scripts/`: serving, conversion, web demo, and tool-call evaluation utilities.
- `dataset/`: expected location for downloaded JSONL datasets.
- `out/`: expected location for trained `.pth` weights.
- `checkpoints/`: expected location for resumable training checkpoints.
- `minimind-3/`: Transformers-format model snapshot appears to be present in this workspace.

## Current Official Workflow

Use README-grounded commands before inventing alternatives.

1. Inference-first sanity check:
   - `python eval_llm.py --load_from ./minimind-3`
   - If using native weights: `python eval_llm.py --load_from ./model --weight full_sft`
2. Fast learning reproduction:
   - Download `pretrain_t2t_mini.jsonl` and `sft_t2t_mini.jsonl` into `./dataset/`.
   - Run from `trainer/`: `python train_pretrain.py`, then `python train_full_sft.py`.
3. Optional later stages:
   - LoRA after SFT.
   - DPO/RLAIF/GRPO/PPO after an SFT model exists.
   - Agentic RL only after the user understands SFT, tool-call formatting, rollout, and reward calculation.

## Architecture Anchors

Explain code to the user in this order when they ask beginner questions:

1. Tokenizer: text to token ids and back; MiniMind uses a compact vocab of 6400.
2. Causal LM objective: predict the next token from previous tokens.
3. Decoder-only Transformer block:
   - token embedding
   - RMSNorm pre-norm
   - self-attention with RoPE and grouped-query attention style `q_heads=8`, `kv_heads=4`
   - residual connection
   - SwiGLU feed-forward network
   - optional MoE feed-forward layer
   - final RMSNorm and LM head
4. Training stages:
   - Pretrain teaches language/statistical knowledge by next-token prediction.
   - SFT teaches instruction-following and chat format.
   - LoRA adapts a model cheaply by training small injected matrices.
   - DPO/RL stages adjust preferences or tool-use behavior after SFT.
5. Inference:
   - chat template builds the prompt.
   - `generate()` repeatedly samples next tokens using temperature/top-p/top-k and optional KV cache.

## Beginner Collaboration Rules

- Prefer concrete repo files and runnable commands over abstract LLM theory.
- When explaining a concept, connect it to at least one local file or function whenever possible.
- Keep each learning task small: one concept, one file, one command, one observation.
- Before changing training parameters, explain expected effects on memory, speed, and learning signal.
- For local training commands, first check device availability with a small PyTorch probe if hardware matters.
- Avoid sending the user into full training before verifying:
  - data files exist under `dataset/`;
  - the conda environment can import `torch`, `transformers`, and `datasets`;
  - `eval_llm.py --load_from ./minimind-3` works or fails with a known reason.
- If a command may download large data/model files or needs network access, ask or use the approved escalation flow.
- Do not retrain tokenizer as a default learning path. Treat tokenizer training as an advanced side quest.
- If writing Obsidian notes later, preserve the user's vault conventions: durable Markdown files, layered rules, and explicit links/cards where appropriate.

## Useful First Checks

Run these when starting a new hands-on MiniMind session:

```bash
conda activate minimind
python - <<'PY'
import torch, transformers, datasets
print("torch", torch.__version__)
print("cuda", torch.cuda.is_available())
print("mps", getattr(torch.backends, "mps", None) and torch.backends.mps.is_available())
print("transformers", transformers.__version__)
print("datasets", datasets.__version__)
PY
```

Then check project assets:

```bash
ls -lh minimind-3/model.safetensors model/tokenizer.json dataset/*.jsonl 2>/dev/null
```
