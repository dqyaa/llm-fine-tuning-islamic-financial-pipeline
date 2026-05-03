"""
Fine-Tuning Script — Qwen2.5-1.5B-Instruct for Islamic Finance
================================================================
QLoRA + Unsloth on Google Colab free T4 GPU (~45 minutes)

Domain: Islamic Finance & Banking (BM/EN bilingual)
Base model: Qwen2.5-1.5B-Instruct
Why Qwen2.5: Native Arabic/Malay vocabulary — critical for Islamic terms
             (riba, sukuk, murabahah, takaful, zakat have Arabic roots)

COLAB SETUP (copy-paste into first cell):
    !pip install "unsloth[colab-new]" trl peft datasets wandb -q
    !pip install bitsandbytes accelerate -q
    # Then: Runtime → Change runtime type → T4 GPU → Run all

TRAINING SUMMARY FOR THIS DOMAIN:
- Dataset: ~800 Islamic finance instruction pairs (BM/EN/code-switch)
- Epochs: 3 (enough for terminology + style adaptation)
- LoRA r=16: Right size for ~800 samples
- Expected VRAM: ~5-6 GB (T4 has 15 GB — safe)
- Expected time: 35-45 minutes on T4
- Expected quality gain: Large (Islamic terms are often hallucinated by base LLMs)
"""

import os
import json
import time
from pathlib import Path
from dataclasses import dataclass

import torch

try:
    from unsloth import FastLanguageModel
    UNSLOTH = True
except ImportError:
    UNSLOTH = False
    print("⚠  Unsloth not found. Run: pip install unsloth")

from datasets import Dataset
from trl import SFTTrainer, SFTConfig


# ── Config ────────────────────────────────────────────────────────────────────

@dataclass
class Config:
    # Model — Qwen2.5 for strong Arabic/Malay vocabulary
    model_name: str = "unsloth/Qwen2.5-1.5B-Instruct-bnb-4bit"
    max_seq_length: int = 2048

    # LoRA — r=16 is optimal for ~800 samples, style + terminology adaptation
    lora_r: int = 16
    lora_alpha: int = 16          # Keep equal to r for neutral scaling
    lora_dropout: float = 0.0     # Unsloth recommendation: 0.0
    target_modules: str = "all-linear"

    # Training — tuned for T4 GPU + Islamic finance dataset size
    learning_rate: float = 2e-4
    num_epochs: int = 3
    batch_size: int = 4
    grad_accum: int = 4           # Effective batch = 16
    warmup_ratio: float = 0.05
    lr_scheduler: str = "cosine"
    weight_decay: float = 0.01

    # Data paths
    train_path: str = "data/processed/train.jsonl"
    val_path: str = "data/processed/val.jsonl"

    # Output
    output_dir: str = "outputs/checkpoints"
    final_dir: str = "outputs/final_model"
    gguf_dir: str = "outputs/gguf"

    # Precision (auto-detected)
    fp16: bool = not torch.cuda.is_bf16_supported()
    bf16: bool = torch.cuda.is_bf16_supported()

    # Logging
    log_steps: int = 10
    eval_steps: int = 50
    save_steps: int = 100
    wandb_project: str = "islamic-finance-llm"
    seed: int = 42


# ── Prompt template ───────────────────────────────────────────────────────────
# Alpaca format — clean, works with Qwen2.5, widely supported

PROMPT = """Below is an instruction about Islamic finance or banking. Write a response that is accurate, helpful, and appropriately uses Islamic finance terminology.

### Instruction:
{}

### Input:
{}

### Response:
{}"""


def format_batch(examples: dict, tokenizer) -> dict:
    texts = []
    for inst, inp, out in zip(
        examples["instruction"],
        examples.get("input", [""] * len(examples["instruction"])),
        examples["output"],
    ):
        texts.append(PROMPT.format(inst, inp or "", out) + tokenizer.eos_token)
    return {"text": texts}


# ── Main training function ────────────────────────────────────────────────────

def train(cfg: Config = None) -> None:
    if cfg is None:
        cfg = Config()

    print("\n" + "="*65)
    print("  Islamic Finance LLM Fine-Tuning")
    print("  Model: Qwen2.5-1.5B-Instruct + QLoRA + Unsloth")
    print("  Domain: Islamic Finance & Banking (BM/EN)")
    print("="*65 + "\n")

    # ── Wandb ──────────────────────────────────────────────────────
    use_wandb = False
    try:
        import wandb
        wandb.init(project=cfg.wandb_project, config={
            "model": cfg.model_name, "lora_r": cfg.lora_r,
            "epochs": cfg.num_epochs, "lr": cfg.learning_rate,
            "domain": "islamic_finance_bilingual_BM_EN",
        })
        use_wandb = True
        print("✓ Weights & Biases tracking enabled")
    except Exception:
        print("ℹ  W&B not configured — training without experiment tracking")

    # ── Load model ─────────────────────────────────────────────────
    print(f"\n🔄 Loading {cfg.model_name}...")
    print(f"   4-bit quantisation (QLoRA) — saves ~75% VRAM vs full precision")

    if UNSLOTH:
        model, tokenizer = FastLanguageModel.from_pretrained(
            model_name=cfg.model_name,
            max_seq_length=cfg.max_seq_length,
            dtype=None,
            load_in_4bit=True,
        )
        model = FastLanguageModel.get_peft_model(
            model,
            r=cfg.lora_r,
            target_modules=cfg.target_modules,
            lora_alpha=cfg.lora_alpha,
            lora_dropout=cfg.lora_dropout,
            bias="none",
            use_gradient_checkpointing="unsloth",
            random_state=cfg.seed,
        )
    else:
        raise RuntimeError("Unsloth required. Run: pip install unsloth")

    # Print trainable params
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"\n  Parameters:")
    print(f"    Total     : {total:>12,}")
    print(f"    Trainable : {trainable:>12,}  ({100*trainable/total:.2f}%)")
    print(f"    Frozen    : {total-trainable:>12,}  (quantised to 4-bit)")

    # ── Load data ──────────────────────────────────────────────────
    print(f"\n📂 Loading Islamic finance training data...")

    def load_jsonl(path: str) -> Dataset:
        rows = []
        with open(path, encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    rows.append(json.loads(line))
        return Dataset.from_list(rows)

    train_ds = load_jsonl(cfg.train_path)
    val_ds = load_jsonl(cfg.val_path)

    print(f"  Train: {len(train_ds)} samples")
    print(f"  Val  : {len(val_ds)} samples")
    print(f"  Note: Domain includes murabahah, takaful, zakat, sukuk, waqf, etc.")

    train_fmt = train_ds.map(lambda x: format_batch(x, tokenizer), batched=True,
                              remove_columns=train_ds.column_names)
    val_fmt = val_ds.map(lambda x: format_batch(x, tokenizer), batched=True,
                          remove_columns=val_ds.column_names)

    # ── Training args ──────────────────────────────────────────────
    Path(cfg.output_dir).mkdir(parents=True, exist_ok=True)

    args = SFTConfig(
        output_dir=cfg.output_dir,
        num_train_epochs=cfg.num_epochs,
        per_device_train_batch_size=cfg.batch_size,
        gradient_accumulation_steps=cfg.grad_accum,
        warmup_ratio=cfg.warmup_ratio,
        learning_rate=cfg.learning_rate,
        fp16=cfg.fp16,
        bf16=cfg.bf16,
        logging_steps=cfg.log_steps,
        eval_strategy="steps",
        eval_steps=cfg.eval_steps,
        save_strategy="steps",
        save_steps=cfg.save_steps,
        save_total_limit=3,
        load_best_model_at_end=True,
        metric_for_best_model="eval_loss",
        lr_scheduler_type=cfg.lr_scheduler,
        weight_decay=cfg.weight_decay,
        seed=cfg.seed,
        report_to="wandb" if use_wandb else "none",
        dataset_text_field="text",
        max_seq_length=cfg.max_seq_length,
        packing=False,
    )

    trainer = SFTTrainer(
        model=model,
        tokenizer=tokenizer,
        train_dataset=train_fmt,
        eval_dataset=val_fmt,
        args=args,
    )

    # ── GPU info ───────────────────────────────────────────────────
    if torch.cuda.is_available():
        props = torch.cuda.get_device_properties(0)
        reserved = round(torch.cuda.max_memory_reserved() / 1024**3, 2)
        total_vram = round(props.total_memory / 1024**3, 2)
        print(f"\n💻 GPU: {props.name}")
        print(f"   Total VRAM   : {total_vram} GB")
        print(f"   Reserved now : {reserved} GB")
        print(f"   Available    : {total_vram - reserved:.1f} GB")
        print(f"   (Training will use ~5-6 GB additional)")

    # ── Train ──────────────────────────────────────────────────────
    print(f"\n🚀 Starting training...")
    print(f"   Epochs         : {cfg.num_epochs}")
    print(f"   Effective batch: {cfg.batch_size * cfg.grad_accum}")
    print(f"   LR             : {cfg.learning_rate}")
    print(f"   LoRA rank      : {cfg.lora_r}")
    print()

    t0 = time.time()
    stats = trainer.train()
    elapsed = time.time() - t0

    print(f"\n{'='*65}")
    print(f"✅ Training complete!")
    print(f"   Time       : {elapsed/60:.1f} min")
    print(f"   Train loss : {stats.training_loss:.4f}")
    if torch.cuda.is_available():
        peak = round(torch.cuda.max_memory_reserved() / 1024**3, 2)
        print(f"   Peak VRAM  : {peak} GB")
    print(f"{'='*65}\n")

    # ── Save ───────────────────────────────────────────────────────
    Path(cfg.final_dir).mkdir(parents=True, exist_ok=True)
    model.save_pretrained(cfg.final_dir)
    tokenizer.save_pretrained(cfg.final_dir)
    print(f"✅ LoRA adapters saved → {cfg.final_dir}")
    print(f"   (Adapter size: ~60-80 MB — tiny! Full model would be ~3 GB)")

    # ── GGUF export ────────────────────────────────────────────────
    if UNSLOTH:
        print(f"\n📦 Exporting GGUF (Q4_K_M) for Ollama local serving...")
        Path(cfg.gguf_dir).mkdir(parents=True, exist_ok=True)
        try:
            model.save_pretrained_gguf(cfg.gguf_dir, tokenizer,
                                        quantization_method="q4_k_m")
            print(f"✅ GGUF saved → {cfg.gguf_dir}")
            print(f"\n   Serve locally with Ollama:")
            print(f"   ollama create islamic-finance-assistant -f {cfg.gguf_dir}/Modelfile")
            print(f"   ollama run islamic-finance-assistant")
        except Exception as e:
            print(f"⚠  GGUF export failed: {e}")

    # ── Push to HuggingFace (optional) ────────────────────────────
    hf_token = os.environ.get("HF_TOKEN")
    if hf_token:
        print(f"\n🤗 Pushing LoRA adapters to Hugging Face...")
        try:
            model.push_to_hub("aliyaalias19/qwen2.5-1.5b-islamic-finance-bm-en",
                               token=hf_token)
            tokenizer.push_to_hub("aliyaalias19/qwen2.5-1.5b-islamic-finance-bm-en",
                                   token=hf_token)
            print("✅ Model pushed to HuggingFace Hub!")
            print("   https://huggingface.co/aliyaalias19/qwen2.5-1.5b-islamic-finance-bm-en")
        except Exception as e:
            print(f"⚠  HF push failed: {e}")
    else:
        print("\nℹ  To push to Hugging Face: set HF_TOKEN env variable")

    if use_wandb:
        import wandb
        wandb.finish()


# ── Entry point ───────────────────────────────────────────────────────────────

if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Fine-tune Qwen2.5 for Islamic Finance")
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--lora-r", type=int, default=16)
    parser.add_argument("--train-data", default="data/processed/train.jsonl")
    parser.add_argument("--val-data", default="data/processed/val.jsonl")
    a = parser.parse_args()

    cfg = Config(
        num_epochs=a.epochs,
        learning_rate=a.lr,
        lora_r=a.lora_r,
        train_path=a.train_data,
        val_path=a.val_data,
    )
    train(cfg)
