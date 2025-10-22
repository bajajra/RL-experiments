# -*- coding: utf-8 -*-
"""
End-to-end GRPO training for Reddit moderation grading with Qwen3-14B + LoRA/QLoRA.

- Input: JSONL with fields:
    {
      "comment": "string",
      "guidelines": ["rule 1", "rule 2", ...]  # or a single string,
      "label": "Yes" or "No"  # Does the comment violate the guidelines?
    }

- Output format to train:
    <think>
    ... model reasoning ...
    </think>
    Yes   # or "No" (and nothing else)

Rewards:
  (1) format_reward:      1 if the completion matches ^<think>.*?</think>(Yes|No)$ else 0
  (2) think_len_reward:   "triangle" reward peaked around a target token length (e.g., 80)
  (3) accuracy_reward:    1 if parsed final answer == ground truth else 0

Hardware: 2×T4 (or 1×T4) via accelerate; uses 4-bit + LoRA to fit.
"""

import os, re, json
from dataclasses import dataclass
from typing import List, Dict, Any, Optional

import torch
from datasets import load_dataset, DatasetDict
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    BitsAndBytesConfig,
)
from peft import LoraConfig
from trl import GRPOConfig, GRPOTrainer

# ----------------------------
# Config (override by CLI envs if you like)
# ----------------------------
MODEL_NAME = os.environ.get("MODEL_NAME", "Qwen/Qwen3-14B")
TRAIN_FILE = os.environ.get("TRAIN_FILE", "data/train.jsonl")
VAL_FILE   = os.environ.get("VAL_FILE",   "data/val.jsonl")
OUT_DIR    = os.environ.get("OUT_DIR",    "qwen3-14b-grpo-moderation")

# Target reasoning token budget for reward shaping
TARGET_THINK_TOKENS = int(os.environ.get("TARGET_THINK_TOKENS", "80"))
MAX_NEW_TOKENS      = int(os.environ.get("MAX_NEW_TOKENS", "128"))

# Generations per prompt (G); keep small for T4s
NUM_GENERATIONS     = int(os.environ.get("NUM_GENERATIONS", "4"))

SEED = int(os.environ.get("SEED", "42"))
torch.manual_seed(SEED)

# ----------------------------
# Load tokenizer & prepare (left padding per TRL GRPO docs)
# ----------------------------
tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME, use_fast=True)
# GRPO expects left padding and a pad_token:
tokenizer.padding_side = "left"
if tokenizer.pad_token is None:
    tokenizer.pad_token = tokenizer.eos_token

# ----------------------------
# Build prompts (chat format; Qwen3 supports enable_thinking=True)
# ----------------------------
SYSTEM_INSTRUCTIONS = (
    "You are a strict moderation judge for a Reddit community. "
    "Given community guidelines and a comment, decide if the comment violates the guidelines. "
    "Output format:\n"
    "<think>\n"
    "Your internal reasoning here.\n"
    "</think>\n"
    "Yes   # if it violates\n"
    "or\n"
    "No    # if it does NOT violate\n"
    "Do not output any extra words, punctuation, or explanation after Yes/No."
)

def make_user_prompt(example: Dict[str, Any]) -> str:
    # Guidelines may be list or string
    gl = example.get("guidelines", "")
    if isinstance(gl, list):
        gl_txt = "\n".join(f"- {g}" for g in gl)
    else:
        gl_txt = str(gl)

    comment = example.get("comment", "")
    return f"Community Guidelines:\n{gl_txt}\n\nReddit Comment:\n\"{comment}\"\n\nDoes the comment violate the guidelines? Respond in the requested format."

def to_messages(example: Dict[str, Any]) -> List[Dict[str, str]]:
    return [
        {"role": "system", "content": SYSTEM_INSTRUCTIONS},
        {"role": "user", "content": make_user_prompt(example)},
    ]

# ----------------------------
# Load datasets and map to "prompt" column expected by TRL (conversational format)
# ----------------------------
def load_jsonl(path: str):
    return load_dataset("json", data_files=path, split="train")

train_ds = load_jsonl(TRAIN_FILE)
eval_ds  = load_jsonl(VAL_FILE) if os.path.exists(VAL_FILE) else None

def add_prompt(example):
    example["prompt"] = to_messages(example)  # conversational format
    return example

train_ds = train_ds.map(add_prompt, remove_columns=[c for c in train_ds.column_names if c != "label" and c != "prompt"])
if eval_ds is not None:
    eval_ds = eval_ds.map(add_prompt, remove_columns=[c for c in eval_ds.column_names if c != "label" and c != "prompt"])

# ----------------------------
# Reward functions
# ----------------------------

# Helper: extract the completion text (handles conversational or plain text)
def _extract_texts_from_completions(completions) -> List[str]:
    texts = []
    for comp in completions:
        # If conversational, comp is [{"role": "assistant", "content": "..."}]
        if isinstance(comp, list):
            if len(comp) > 0 and isinstance(comp[0], dict) and "content" in comp[0]:
                texts.append(comp[0]["content"])
            else:
                texts.append(str(comp))
        else:
            texts.append(str(comp))
    return texts

# Reward (1): format compliance: <think>...</think>(Yes|No) with nothing trailing.
FORMAT_REGEX = re.compile(r"^<think>[\s\S]*?</think>(Yes|No)$", re.MULTILINE)

def format_reward(completions, **kwargs):
    texts = _extract_texts_from_completions(completions)
    return [1.0 if FORMAT_REGEX.match(t.strip()) else 0.0 for t in texts]

# Reward (2): reasoning length (token count inside <think>…</think>), triangle peak at TARGET_THINK_TOKENS
def think_len_reward(completions, **kwargs):
    texts = _extract_texts_from_completions(completions)
    scores = []
    for t in texts:
        m = re.search(r"<think>([\s\S]*?)</think>", t)
        if not m:
            scores.append(0.0)
            continue
        think = m.group(1)
        # tokenize the reasoning only
        n_tokens = len(tokenizer(think, add_special_tokens=False).input_ids)
        # triangular reward peaked at TARGET_THINK_TOKENS, tapering to 0 at 0 and at 2*target
        T = max(TARGET_THINK_TOKENS, 1)
        if n_tokens >= 2 * T:
            r = 0.0
        else:
            r = 1.0 - abs(n_tokens - T) / T
        scores.append(float(max(0.0, r)))
    return scores

# Reward (3): accuracy reward vs. dataset label
def accuracy_reward(completions, label=None, **kwargs):
    texts = _extract_texts_from_completions(completions)
    gold = label if label is not None else []
    out = []
    for i, t in enumerate(texts):
        # final token must be Yes or No
        ans_match = re.search(r"(Yes|No)$", t.strip())
        pred = ans_match.group(1) if ans_match else None
        gt = str(gold[i]) if i < len(gold) else None
        out.append(1.0 if pred is not None and gt is not None and pred == gt else 0.0)
    return out

# Package rewards for GRPO (weights can be tuned)
REWARD_FUNCS = [format_reward, think_len_reward, accuracy_reward]
REWARD_WEIGHTS = [1.0, 0.5, 1.0]

# ----------------------------
# BitsAndBytes 4-bit + LoRA/QLoRA (fits on T4)
# ----------------------------
bnb_config = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_quant_type="nf4",
    bnb_4bit_use_double_quant=True,
    bnb_4bit_compute_dtype=torch.float16,  # T4-friendly
)

peft_config = LoraConfig(
    r=16,
    lora_alpha=32,
    lora_dropout=0.05,
    bias="none",
    task_type="CAUSAL_LM",
    target_modules=["q_proj","k_proj","v_proj","o_proj","gate_proj","up_proj","down_proj"],
)

# ----------------------------
# GRPO config tuned for small GPUs
# ----------------------------
args = GRPOConfig(
    output_dir=OUT_DIR,
    per_device_train_batch_size=1,     # small for T4
    gradient_accumulation_steps=8,     # increase effective batch
    num_train_epochs=1.0,
    max_steps=-1,                      # or set a fixed number, e.g., 4000
    learning_rate=5e-6,
    warmup_ratio=0.05,
    logging_steps=10,
    save_steps=500,
    save_total_limit=3,
    report_to="none",

    # Generation config for online sampling
    num_generations=NUM_GENERATIONS,               # G (keep small)
    max_prompt_length=1024,
    max_completion_length=MAX_NEW_TOKENS,
    temperature=0.6,                  # Qwen3 “thinking” best-practice
    top_p=0.95,
    top_k=20,

    # Stable GRPO settings per docs
    loss_type="dapo",                 # token-normalized objective
    scale_rewards="batch",            # robust reward scaling
    mask_truncated_completions=True,  # recommended

    # Keep beta=0 to avoid ref model (saves VRAM on T4)
    beta=0.0,

    # Memory
    gradient_checkpointing=True,
    fp16=True,
)

# ----------------------------
# Trainer
# ----------------------------
trainer = GRPOTrainer(
    model=MODEL_NAME,
    args=args,
    train_dataset=train_ds,
    eval_dataset=eval_ds,
    reward_funcs=REWARD_FUNCS,
    reward_weights=REWARD_WEIGHTS,
    processing_class=tokenizer,                # left padding set above
    peft_config=peft_config,                   # LoRA wrap
    model_init_kwargs=dict(
        quantization_config=bnb_config,
        device_map="auto",
        attn_implementation="sdpa",            # good default for T4
        torch_dtype="auto",
        trust_remote_code=True,                # Qwen3 uses built-in HF code (safe)
    ),
)

# Disable dropout for determinism if you later enable a ref model
trainer.model.config.use_cache = False

# Important: Qwen3 chatting + thinking is controlled at templating time.
# TRL handles tokenization internally, but we ensure prompts are conversational
# and Qwen3 will see enable_thinking=True via chat template automatically.
# (If you need to force, pass generation_kwargs or custom collator.)

if __name__ == "__main__":
    trainer.train()
    trainer.save_model()
    # Save the tokenizer & LoRA adapters
    tokenizer.save_pretrained(OUT_DIR)
    print("Training complete. Adapter + tokenizer saved to:", OUT_DIR)
