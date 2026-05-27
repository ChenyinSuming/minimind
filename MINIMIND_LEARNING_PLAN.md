# MiniMind Learning Plan

This plan is for learning LLM fundamentals through the local MiniMind project, not for chasing the best benchmark score. Keep the cycle small: read one file, run one command, record one observation.

## Learning Goals

- Understand the mainstream decoder-only LLM architecture from executable PyTorch code.
- Understand the difference between pretraining, SFT, LoRA, DPO/RL, tool use, and Agentic RL.
- Build a habit of connecting theory notes to concrete repo files and training artifacts.
- Gradually move durable notes into the Obsidian vault at `/Users/zxmac/Library/Mobile Documents/iCloud~md~obsidian/Documents/work` when concepts become clear enough to keep.

## Phase 0: Environment and Baseline

Goal: confirm the installed environment and the bundled model can run before studying or training.

Actions:

1. Activate the environment:

```bash
conda activate minimind
```

2. Check core packages and hardware backend:

```bash
python - <<'PY'
import torch, transformers, datasets
print("torch", torch.__version__)
print("cuda", torch.cuda.is_available())
print("mps", getattr(torch.backends, "mps", None) and torch.backends.mps.is_available())
print("transformers", transformers.__version__)
print("datasets", datasets.__version__)
PY
```

3. Run the existing Transformers-format model:

```bash
python eval_llm.py --load_from ./minimind-3
```

What to learn:

- What a tokenizer does.
- What a model checkpoint is.
- What prompt, generated tokens, temperature, and top-p mean.

Suggested note:

- `MiniMind-00-环境与首次推理.md`

## Phase 1: Read the Model Like a Map

Goal: understand the forward path from token ids to next-token logits.

Primary file:

- `model/model_minimind.py`

Reading order:

1. `MiniMindConfig`
2. `RMSNorm`
3. `precompute_freqs_cis()` and `apply_rotary_pos_emb()`
4. `Attention`
5. `FeedForward`
6. `MOEFeedForward`
7. `MiniMindBlock`
8. `MiniMindModel`
9. `MiniMindForCausalLM.forward()`
10. `MiniMindForCausalLM.generate()`

What to learn:

- Decoder-only Transformer.
- Causal attention.
- RoPE positional encoding.
- RMSNorm and residual connections.
- SwiGLU feed-forward network.
- Dense vs MoE.
- Why logits become a cross-entropy loss during training.

Suggested note:

- `MiniMind-01-模型结构代码导读.md`

## Phase 2: Understand Data and Labels

Goal: understand what each dataset class feeds into the model and what tokens are counted in loss.

Primary file:

- `dataset/lm_dataset.py`

Reading order:

1. `PretrainDataset`
2. `SFTDataset.create_chat_prompt()`
3. `SFTDataset.generate_labels()`
4. `DPODataset`
5. `RLAIFDataset`
6. `AgentRLDataset`

What to learn:

- Pretrain data is plain `{"text": ...}` next-token prediction.
- SFT data is chat-formatted `conversations`.
- SFT masks user/system tokens with `-100`, so loss focuses on assistant tokens.
- DPO compares chosen vs rejected answers.
- RL/Agent datasets often leave room for rollout rather than storing only fixed answers.

Suggested note:

- `MiniMind-02-数据格式与loss-mask.md`

## Phase 3: Run the Small Training Path

Goal: reproduce the minimal two-stage route: pretrain then SFT.

Required dataset files:

- `dataset/pretrain_t2t_mini.jsonl`
- `dataset/sft_t2t_mini.jsonl`

Official commands:

```bash
cd trainer
python train_pretrain.py
python train_full_sft.py
```

If training is slow or memory-limited, first reduce scope instead of jumping to advanced stages:

```bash
cd trainer
python train_pretrain.py --epochs 1 --batch_size 4 --accumulation_steps 4 --num_workers 0 --save_interval 200
python train_full_sft.py --epochs 1 --batch_size 4 --accumulation_steps 4 --num_workers 0 --save_interval 200
```

What to observe:

- Loss trend.
- GPU/CPU/MPS speed.
- Output files under `out/`.
- Resume files under `checkpoints/`.

Suggested note:

- `MiniMind-03-第一次训练记录.md`

## Phase 4: Compare Pretrain vs SFT Behavior

Goal: see why pretraining alone is not the same as an assistant.

Commands:

```bash
python eval_llm.py --load_from ./model --weight pretrain
python eval_llm.py --load_from ./model --weight full_sft
```

What to learn:

- Pretrain mainly continues text.
- SFT follows chat instructions better.
- Chat template changes how the same model sees a conversation.
- A small model can learn format before it becomes factually strong.

Suggested note:

- `MiniMind-04-Pretrain与SFT效果对比.md`

## Phase 5: LoRA as Controlled Adaptation

Goal: learn parameter-efficient fine-tuning only after SFT is clear.

Primary files:

- `model/model_lora.py`
- `trainer/train_lora.py`

What to learn:

- Which parameters are frozen.
- Which LoRA parameters are trainable.
- How LoRA weights are saved and merged.
- Why LoRA is for adaptation, not a replacement for pretraining.

Suggested note:

- `MiniMind-05-LoRA微调机制.md`

## Phase 6: Preference Learning and RL

Goal: understand the motivation and mechanics before running expensive or confusing scripts.

Primary files:

- `trainer/train_dpo.py`
- `trainer/train_ppo.py`
- `trainer/train_grpo.py`
- `trainer/train_agent.py`
- `trainer/rollout_engine.py`

Learning order:

1. DPO: chosen vs rejected.
2. PPO/GRPO: generate responses, score them, optimize policy.
3. Agentic RL: multi-turn tool calls, simulated tool execution, reward shaping.

What to learn:

- Reference model vs policy model.
- Reward/rejection signal.
- Rollout.
- Tool-call formatting.
- Why RL is later-stage alignment rather than the first thing to learn.

Suggested note:

- `MiniMind-06-DPO-RL-AgenticRL总览.md`

## Phase 7: Build the Knowledge Base Loop

Goal: turn experiments into durable understanding.

Recommended note pattern:

```markdown
# MiniMind topic title

## My current question

## Code location

## What I ran

## What happened

## Concept learned

## Still unclear
```

Good first Obsidian entry points:

- A MiniMind project note under the existing project or resource area.
- A small series of concept cards once each concept becomes stable:
  - Tokenizer
  - Decoder-only Transformer
  - Causal LM loss
  - Chat template
  - SFT loss mask
  - LoRA
  - DPO
  - Rollout
  - Tool use

## Practical Rule

Do not try to learn the whole repo in one pass. The correct first loop is:

1. Run inference.
2. Read model forward path.
3. Read pretrain/SFT dataset code.
4. Run a very small training job.
5. Compare generated behavior.
6. Write one durable note.
7. Ask Codex the next concrete question.

