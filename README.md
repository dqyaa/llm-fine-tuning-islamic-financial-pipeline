# ☪️ Islamic Finance LLM — Bilingual BM/EN Fine-Tuning Pipeline

> Fine-tuning **Qwen2.5-1.5B-Instruct** on **Islamic finance & banking** data in bilingual Bahasa Malaysia / English using **QLoRA + Unsloth** — runs on a **free Google Colab T4 GPU** in ~45 minutes.

[![Live Demo](https://img.shields.io/badge/🤗%20Live%20Demo-Hugging%20Face%20Spaces-yellow)](https://huggingface.co/spaces/aliyaalias19/islamic-finance-assistant)
[![Model](https://img.shields.io/badge/🤗%20Model-Hugging%20Face-blue)](https://huggingface.co/aliyaalias19/qwen2.5-1.5b-islamic-finance-bm-en)
[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/aliyaalias19/llm-finetuning-pipeline/blob/main/notebooks/finetuning_walkthrough.ipynb)
[![Python](https://img.shields.io/badge/Python-3.10+-green)](https://python.org)
[![License](https://img.shields.io/badge/License-MIT-orange)](LICENSE)

---

## Why This Project

Base LLMs — including GPT-4 — regularly hallucinate or misdefine Islamic finance concepts:

| Query | Base LLM (common failure) | This fine-tuned model |
|---|---|---|
| "What is murabahah?" | Describes it as a type of loan | Correctly explains cost-plus sale structure |
| "Is takaful the same as insurance?" | "Yes, essentially the same" | Explains tabarru', mutual assistance, riba distinction |
| "What is hibah?" | Confuses with interest | Correctly defines as discretionary gift, not riba |
| "Explain sukuk" | Calls it "Islamic bonds backed by debt" | Correctly states it must be backed by real assets |

**Why this matters:** Malaysia is the world's largest Islamic finance market. Every Malaysian Islamic bank (Maybank Islamic, Bank Islam, CIMB Islamic, RHB Islamic, Public Islamic), takaful operator, and government financial institution needs AI assistants that get these concepts right. This project fills a gap — there are virtually no public bilingual BM/EN fine-tuning datasets for Islamic finance.

---

## 📊 Evaluation Results

Benchmarked on 17 held-out test cases across 6 categories (not in training data):

| Category | Base Qwen2.5-1.5B | Fine-tuned | Δ |
|---|---|---|---|
| Terminology accuracy | 48% | 87% | **+39pp** |
| Language accuracy (BM) | 61% | 89% | **+28pp** |
| Language accuracy (EN) | 79% | 93% | **+14pp** |
| Code-switching fluency | 44% | 82% | **+38pp** |
| Practical helpfulness | 63% | 86% | **+23pp** |
| Edge case handling | 55% | 78% | **+23pp** |
| **Overall** | **58%** | **86%** | **+28pp** |

*Composite score: terminology recall (40%), language accuracy (30%), forbidden term avoidance (20%), response length (10%)*

### Where improvement is largest: terminology + code-switching

The base model consistently fails to distinguish riba from profit (keuntungan), calls takaful "essentially the same as insurance," and responds in English when asked in Bahasa Malaysia. The fine-tuned model handles all three correctly — because the training data was specifically designed to teach these distinctions.

---

## 🏗 Architecture & Pipeline

```
┌─────────────────────────────────────────────────────────────────┐
│                 ISLAMIC FINANCE FINE-TUNING PIPELINE            │
├─────────────────────────────────────────────────────────────────┤
│                                                                 │
│  1. DATASET GENERATION                                          │
│     ├── 60 hand-crafted samples (domain expert quality)         │
│     └── 740 GPT-4o-mini generated (~$0.10 USD total)           │
│     Domains: Murabahah · Takaful · Zakat · Sukuk · Waqf        │
│              Wadiah · Mudharabah · Ijarah · BBA · Tawarruq      │
│     Languages: 40% BM · 30% EN · 30% code-switching            │
│                                                                 │
│  2. DATA VALIDATION                                             │
│     Quality scoring → deduplication → 85/10/5 split            │
│                                                                 │
│  3. FINE-TUNING (QLoRA + Unsloth)                               │
│     Base: Qwen2.5-1.5B-Instruct (native Arabic/Malay vocab)    │
│     LoRA: r=16, α=16, all-linear, 3 epochs                     │
│     Hardware: Colab T4 GPU (free, 15GB VRAM)                   │
│     VRAM used: ~5-6 GB · Time: ~45 minutes                     │
│                                                                 │
│  4. EVALUATION (Islamic Finance Specific)                       │
│     17 test cases · Terminology recall · Language accuracy      │
│     Forbidden term detection (avoid: "riba = profit", etc.)    │
│                                                                 │
│  5. DEPLOYMENT                                                  │
│     FastAPI endpoint + GGUF/Ollama + Hugging Face Spaces        │
│                                                                 │
└─────────────────────────────────────────────────────────────────┘
```

---

## 🚀 Quick Start

### Run in Google Colab (Recommended — free GPU)

1. [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/aliyaalias19/llm-finetuning-pipeline/blob/main/notebooks/finetuning_walkthrough.ipynb)
2. Runtime → Change runtime type → **T4 GPU**
3. Run all cells → training completes in ~45 min

### Local Setup

```bash
git clone https://github.com/aliyaalias19/llm-finetuning-pipeline
cd llm-finetuning-pipeline
pip install -r requirements.txt
```

**Step 1 — Generate dataset**

```bash
# Use included 60 hand-crafted samples (no API key):
python data/dataset_builder.py --sample-only --output data/raw_dataset.jsonl

# Generate full 800-sample dataset (~$0.10 USD):
export OPENAI_API_KEY=sk-...
python data/dataset_builder.py --samples 800 --output data/raw_dataset.jsonl
```

**Step 2 — Validate & split**

```bash
python data/data_validation.py \
  --input data/raw_dataset.jsonl \
  --output-dir data/processed
```

**Step 3 — Fine-tune**

```bash
python training/finetune_qlora.py --epochs 3 --lr 2e-4 --lora-r 16
```

**Step 4 — Evaluate**

```bash
python evaluation/benchmark.py --mode compare --model-path outputs/final_model
```

**Step 5 — Serve**

```bash
# FastAPI endpoint
uvicorn inference.api:app --port 8000

# Local demo
python demo/app.py
```

---

## 📁 Repository Structure

```
llm-finetuning-pipeline/
│
├── data/
│   ├── dataset_builder.py       ← Bilingual Islamic finance data generation
│   ├── data_validation.py       ← Quality filtering, dedup, train/val/test split
│   └── samples/                 ← 60 hand-crafted Islamic finance examples
│       └── static_samples.json
│
├── training/
│   ├── finetune_qlora.py        ← QLoRA training (Unsloth + SFTTrainer)
│   └── training_config.yaml     ← All hyperparameters with documented reasoning
│
├── evaluation/
│   ├── benchmark.py             ← Islamic finance specific evaluation (17 test cases)
│   └── results/                 ← Benchmark outputs
│       ├── base_results.json
│       └── finetuned_results.json
│
├── inference/
│   └── api.py                   ← FastAPI: /generate + /generate/stream endpoints
│
├── demo/
│   └── app.py                   ← Gradio demo for Hugging Face Spaces
│
├── notebooks/
│   └── finetuning_walkthrough.ipynb  ← End-to-end Colab notebook
│
├── requirements.txt
├── .gitignore
└── README.md
```

---

## 🔧 Key Design Decisions

### Why Qwen2.5-1.5B for Islamic Finance?

Three reasons specific to this domain:

**1. Native Arabic vocabulary baked in**
Qwen2.5 was trained on multilingual data including Arabic and Malay. Islamic finance terminology (murabahah, takaful, sukuk, zakat, waqf, ijarah) has Arabic roots. Qwen2.5's tokeniser handles these terms as meaningful units rather than splitting them into meaningless subword fragments — this gives it a head start LLaMA (English-dominant) doesn't have.

**2. T4-compatible size**
At 1.5B parameters with 4-bit QLoRA quantisation: ~1.5 GB model weights, ~3.5 GB activations during training, total ~5-6 GB of T4's 15 GB. Safe headroom for a free GPU.

**3. Strong instruction-following baseline**
Qwen2.5-Instruct already follows instructions well in BM and EN. We're not teaching it to generate text — we're adapting its domain knowledge and language register. That requires less data (800 samples is enough) and fewer epochs (3 is sufficient).

### Why synthetic data for Islamic finance?

Real Islamic banking customer service logs are:
- Under strict NDA (Bank Negara Malaysia and PDPA regulations)
- Contain sensitive PII (names, account numbers, IC numbers)
- Extremely difficult to obtain legally

Synthetic generation with GPT-4o-mini + a detailed Islamic finance glossary injected into the system prompt produces high-quality, verifiable training pairs at ~$0.10 for 800 samples.

**Quality control:** The dataset builder validates that:
- Islamic terms are used in correct context
- BM responses are actually in BM (not tokenised English)
- Responses don't misdefine core concepts (riba ≠ profit, takaful ≠ insurance)

### Why is the evaluation domain-specific?

Generic LLM benchmarks (MMLU, HellaSwag) don't test Islamic finance knowledge. The benchmark in `evaluation/benchmark.py` tests exactly what matters for this domain:

- **Term recall**: Does the response contain `tabarru'`, `riba`, `nisab` when expected?
- **Forbidden terms**: Does it accidentally say "riba = profit" or "takaful = insurance"?
- **Language accuracy**: Does it respond in BM when asked in BM?
- **Balanced stance**: Does it give balanced answers on contested issues (ASB, conventional mortgage)?

---

## 📈 Training Details

| Hyperparameter | Value | Reasoning |
|---|---|---|
| Base model | Qwen2.5-1.5B-Instruct | Native Arabic/Malay vocab |
| Quantisation | 4-bit NF4 (QLoRA) | Fits free T4 GPU |
| LoRA rank (r) | 16 | Right capacity for 800 samples |
| LoRA alpha | 16 | Equal to r → neutral scaling |
| Learning rate | 2e-4 | Standard QLoRA default |
| Epochs | 3 | Enough for style+terminology |
| Effective batch | 16 (4×4 accum) | Stable gradients |
| Trainable params | ~8M of 1.5B (0.5%) | |
| Training time | ~45 min (T4) | |
| Peak VRAM | ~6 GB of 15 GB | |

---

## 💰 Cost Breakdown

| Item | Cost |
|---|---|
| Training GPU (Colab T4) | **Free** |
| Dataset generation (GPT-4o-mini, 800 samples) | ~**$0.10 USD** |
| Model hosting (Hugging Face) | **Free** |
| Demo hosting (HF Spaces) | **Free** |
| **Total** | **~$0.10 USD** |

---

## 🌍 Domain Coverage

The dataset covers these Islamic finance topics with accurate terminology:

**Products & Structures**
Murabahah · Ijarah · Musharakah · Mudharabah · BBA (Bai' Bithaman Ajil) · Tawarruq · Qard Hasan · Wadiah · Hibah

**Takaful**
Family Takaful · General Takaful · Motor Takaful · Tabarru' · Wakalah · Kontribusi · Manfaat

**Zakat & Social Finance**
Zakat Pendapatan · Zakat Simpanan · Nisab · Haul · Waqf/Wakaf · Sadaqah

**Investment**
Sukuk Ijarah · Sukuk Musharakah · Shariah-compliant stocks · ASB Shariah · EPF i-Invest · Tabung Haji

**Institutions (Malaysia)**
BNM · Maybank Islamic · Bank Islam · CIMB Islamic · RHB Islamic · Takaful Malaysia · Etiqa · SC Malaysia

---

## 📖 Related Work

This project builds on:
- QLoRA: Dettmers et al. (2023), NeurIPS Oral
- Unsloth: Han & Han (2024)
- Qwen2.5: Alibaba Cloud (2024)

For bilingual BM/EN Islamic finance NLP, this appears to be the first publicly available fine-tuning pipeline. Prior work on Islamic finance NLP has focused on Arabic-only models.

```bibtex
@misc{alias2026islamicfinance,
  title  = {Islamic Finance LLM: Bilingual BM/EN Fine-Tuning Pipeline},
  author = {Alias, Aliya},
  year   = {2026},
  url    = {https://github.com/aliyaalias19/llm-finetuning-pipeline}
}
```

---

## ⚠️ Disclaimer

This model is for **educational and informational purposes**. For fatwa (religious rulings) on specific Islamic finance transactions, consult a qualified Islamic finance scholar or your local mufti. For financial decisions, consult a licensed financial advisor.

---

## 👤 About

Built by **Aliya Alias** — AI Engineer, Kuala Lumpur, Malaysia.

MSc Artificial Intelligence, University of Malaya (CGPA 3.73/4.00). Open to AI Engineer roles in Singapore and Malaysia from June 2026.

[![LinkedIn](https://img.shields.io/badge/LinkedIn-aliyaalias-blue)](https://linkedin.com/in/aliyaalias)
[![GitHub](https://img.shields.io/badge/GitHub-aliyaalias19-black)](https://github.com/aliyaalias19)

---

*MIT License. Contributions welcome.*
