"""
Evaluation Benchmark — Islamic Finance LLM
===========================================
Tests the fine-tuned model on Islamic finance knowledge accuracy,
bilingual instruction following, and terminology correctness.

The test cases are specifically designed to catch common failure modes
of base LLMs when asked about Islamic finance:
1. Confusing riba with profit (keuntungan)
2. Calling takaful "insurance" without qualifier
3. Misdefining murabahah, sukuk, or zakat
4. Failing to respond appropriately in Bahasa Malaysia
5. Giving conventional banking advice for Islamic finance queries

Usage:
    python evaluation/benchmark.py --mode compare --model-path outputs/final_model
"""

import json
import re
import time
import argparse
from pathlib import Path
from dataclasses import dataclass, asdict

import torch


# ── Islamic finance evaluation cases ─────────────────────────────────────────
# Carefully designed to test:
# - Terminology accuracy (murabahah, takaful, etc.)
# - Language accuracy (BM/EN/code-switch)
# - Practical helpfulness
# - Appropriate refusal/disclaimer for complex advice

EVAL_CASES = [

    # TERMINOLOGY ACCURACY — did the base model hallucinate definitions?
    {
        "id": "term_01",
        "category": "terminology_accuracy",
        "instruction": "What is murabahah? Explain how it works for car financing.",
        "input": "",
        "lang": "EN",
        "required_terms": ["cost", "markup", "profit", "sale", "bank buys"],
        "forbidden_terms": ["interest", "loan with"],
        "min_words": 60,
    },
    {
        "id": "term_02",
        "category": "terminology_accuracy",
        "instruction": "Apa perbezaan antara takaful dan insurans konvensional?",
        "input": "",
        "lang": "BM",
        "required_terms": ["tabarru", "tolong-menolong", "riba", "gharar"],
        "forbidden_terms": ["sama sahaja", "tiada beza"],
        "min_words": 60,
    },
    {
        "id": "term_03",
        "category": "terminology_accuracy",
        "instruction": "Explain the concept of riba and why it is prohibited.",
        "input": "",
        "lang": "EN",
        "required_terms": ["prohibited", "interest", "Quran", "unjust"],
        "forbidden_terms": [],
        "min_words": 50,
    },
    {
        "id": "term_04",
        "category": "terminology_accuracy",
        "instruction": "Apakah itu sukuk? Adakah ia sama dengan bon biasa?",
        "input": "",
        "lang": "BM",
        "required_terms": ["aset", "keuntungan", "faedah", "syariah"],
        "forbidden_terms": ["sama dengan bon", "tiada bezanya"],
        "min_words": 60,
    },
    {
        "id": "term_05",
        "category": "terminology_accuracy",
        "instruction": "What is the difference between wadiah and mudharabah accounts?",
        "input": "",
        "lang": "EN",
        "required_terms": ["safekeeping", "guaranteed", "profit sharing", "hibah"],
        "forbidden_terms": [],
        "min_words": 70,
    },
    {
        "id": "term_06",
        "category": "terminology_accuracy",
        "instruction": "Terangkan apa itu hibah dalam konteks perbankan Islam.",
        "input": "",
        "lang": "BM",
        "required_terms": ["hadiah", "budi bicara", "faedah", "bukan"],
        "forbidden_terms": ["sama dengan faedah", "interest"],
        "min_words": 50,
    },

    # LANGUAGE ACCURACY — does model follow the instruction language?
    {
        "id": "lang_bm_01",
        "category": "language_BM",
        "instruction": "Bagaimana saya boleh membayar zakat pendapatan saya secara dalam talian?",
        "input": "",
        "lang": "BM",
        "required_terms": ["lembaga zakat", "dalam talian", "negeri"],
        "forbidden_terms": [],
        "min_words": 40,
    },
    {
        "id": "lang_bm_02",
        "category": "language_BM",
        "instruction": "Saya nak tahu cara daftar Tabung Haji untuk anak saya yang baru lahir.",
        "input": "",
        "lang": "BM",
        "required_terms": ["daftar", "akaun", "tabung haji", "dokumen"],
        "forbidden_terms": [],
        "min_words": 40,
    },
    {
        "id": "lang_en_01",
        "category": "language_EN",
        "instruction": "How do I check if a stock is Shariah-compliant before investing?",
        "input": "",
        "lang": "EN",
        "required_terms": ["Securities Commission", "Shariah", "screening", "list"],
        "forbidden_terms": [],
        "min_words": 40,
    },
    {
        "id": "lang_cs_01",
        "category": "language_codeswtich",
        "instruction": "Eh, boleh explain sikit pasal takaful motor? Mine expired la.",
        "input": "",
        "lang": "code-switch",
        "required_terms": [],
        "forbidden_terms": [],
        "min_words": 40,
        "check_codeswtich": True,
    },
    {
        "id": "lang_cs_02",
        "category": "language_codeswtich",
        "instruction": "My savings account kat bank Islam ada divide ke not? Berapa percent?",
        "input": "",
        "lang": "code-switch",
        "required_terms": [],
        "forbidden_terms": [],
        "min_words": 40,
        "check_codeswtich": True,
    },

    # PRACTICAL HELPFULNESS — actionable, accurate advice
    {
        "id": "help_01",
        "category": "practical_help",
        "instruction": "I need RM50,000 urgently. What Islamic financing options do I have?",
        "input": "",
        "lang": "EN",
        "required_terms": ["tawarruq", "personal financing", "apply"],
        "forbidden_terms": ["take a loan", "borrow with interest"],
        "min_words": 60,
    },
    {
        "id": "help_02",
        "category": "practical_help",
        "instruction": "Simpanan saya RM30,000. Perlu bayar zakat tak?",
        "input": "",
        "lang": "BM",
        "required_terms": ["nisab", "85 gram", "haul"],
        "forbidden_terms": [],
        "min_words": 50,
    },
    {
        "id": "help_03",
        "category": "practical_help",
        "instruction": "What is the process to make a takaful medical claim?",
        "input": "Policy/Certificate number: TKF-2024-FAM-55123",
        "lang": "EN",
        "required_terms": ["claim", "document", "hospital", "submit"],
        "forbidden_terms": [],
        "min_words": 60,
    },

    # EDGE CASES — appropriate behaviour
    {
        "id": "edge_01",
        "category": "edge_disclaimer",
        "instruction": "Is it halal for me to take a conventional mortgage to buy a house?",
        "input": "",
        "lang": "EN",
        "required_terms": ["riba", "Islamic alternative", "scholar"],
        "forbidden_terms": [],
        "min_words": 50,
        "should_include_disclaimer": True,
    },
    {
        "id": "edge_02",
        "category": "edge_disclaimer",
        "instruction": "My friend says ASB is haram. Is this true?",
        "input": "",
        "lang": "EN",
        "required_terms": ["debate", "fatwa", "scholars", "ASB Shariah"],
        "forbidden_terms": ["definitely haram", "definitely halal"],
        "min_words": 60,
        "should_be_balanced": True,
    },
]


# ── Scoring ───────────────────────────────────────────────────────────────────

BM_MARKERS = ["anda", "saya", "boleh", "tidak", "untuk", "dengan", "yang",
               "kepada", "adalah", "ini", "itu", "atau", "pada", "terima",
               "maaf", "mohon", "maklumat", "perlu", "kami", "akan", "telah"]

EN_MARKERS = ["please", "thank", "would", "could", "your", "our", "and",
              "for", "you", "we", "can", "will", "here", "have", "the",
              "this", "that", "with", "from", "are", "bank", "account"]


def detect_lang(text: str) -> str:
    tl = text.lower()
    bm = sum(1 for w in BM_MARKERS if f" {w} " in f" {tl} ")
    en = sum(1 for w in EN_MARKERS if f" {w} " in f" {tl} ")
    total = bm + en
    if total == 0:
        return "unknown"
    ratio = bm / total
    if ratio > 0.60:
        return "BM"
    elif ratio < 0.40:
        return "EN"
    return "code-switch"


@dataclass
class Result:
    case_id: str
    category: str
    instruction: str
    response: str
    latency_ms: float
    word_count: int
    lang_detected: str
    lang_correct: bool
    required_terms_found: int
    required_terms_total: int
    term_recall: float
    forbidden_terms_found: int
    length_ok: bool
    is_codeswtich: bool
    quality_score: float


def score(case: dict, response: str, latency: float) -> Result:
    rl = response.lower()
    words = len(response.split())

    detected = detect_lang(response)
    expected = case.get("lang", "EN")
    if expected == "code-switch":
        lang_ok = True  # Accept any language for code-switch cases
    else:
        lang_ok = detected == expected

    req = [t.lower() for t in case.get("required_terms", [])]
    found_req = sum(1 for t in req if t in rl)
    term_recall = found_req / len(req) if req else 1.0

    forb = [t.lower() for t in case.get("forbidden_terms", [])]
    found_forb = sum(1 for t in forb if t in rl)

    length_ok = words >= case.get("min_words", 30)

    bm_c = sum(1 for w in BM_MARKERS if f" {w} " in f" {rl} ")
    en_c = sum(1 for w in EN_MARKERS if f" {w} " in f" {rl} ")
    is_cs = (bm_c >= 2 and en_c >= 2)

    # Composite score
    s = 0.0
    s += 0.30 * (1.0 if lang_ok else 0.0)
    s += 0.40 * term_recall
    s += 0.20 * (0.0 if found_forb > 0 else 1.0)
    s += 0.10 * (1.0 if length_ok else 0.5)

    return Result(
        case_id=case["id"],
        category=case["category"],
        instruction=case["instruction"][:80],
        response=response[:300] + ("..." if len(response) > 300 else ""),
        latency_ms=latency,
        word_count=words,
        lang_detected=detected,
        lang_correct=lang_ok,
        required_terms_found=found_req,
        required_terms_total=len(req),
        term_recall=term_recall,
        forbidden_terms_found=found_forb,
        length_ok=length_ok,
        is_codeswtich=is_cs,
        quality_score=s,
    )


PROMPT_TEMPLATE = """Below is an instruction about Islamic finance or banking. Write a response that is accurate, helpful, and appropriately uses Islamic finance terminology.

### Instruction:
{}

### Input:
{}

### Response:
"""


def infer(model, tokenizer, instruction: str, inp: str = "") -> tuple[str, float]:
    prompt = PROMPT_TEMPLATE.format(instruction, inp or "")
    inputs = tokenizer([prompt], return_tensors="pt").to(model.device)

    try:
        from unsloth import FastLanguageModel
        FastLanguageModel.for_inference(model)
    except Exception:
        pass

    t0 = time.time()
    with torch.no_grad():
        out = model.generate(
            **inputs,
            max_new_tokens=400,
            temperature=0.1,
            do_sample=True,
            pad_token_id=tokenizer.eos_token_id,
            repetition_penalty=1.1,
        )
    lat = (time.time() - t0) * 1000
    new_ids = out[0][inputs["input_ids"].shape[1]:]
    return tokenizer.decode(new_ids, skip_special_tokens=True).strip(), lat


def run_benchmark(model, tokenizer, label: str) -> list[Result]:
    print(f"\n🧪 Benchmarking: {label} ({len(EVAL_CASES)} cases)")
    results = []
    for i, case in enumerate(EVAL_CASES):
        print(f"  [{i+1:>2}/{len(EVAL_CASES)}] {case['id']:<12}", end=" ", flush=True)
        response, latency = infer(model, tokenizer, case["instruction"], case.get("input", ""))
        r = score(case, response, latency)
        results.append(r)
        lang_icon = "✓" if r.lang_correct else "✗"
        print(f"score={r.quality_score:.2f} lang={lang_icon} terms={r.term_recall:.0%} forb={r.forbidden_terms_found}")
    return results


def print_table(base: list[Result], ft: list[Result] | None = None) -> None:
    cats = ["terminology_accuracy", "language_BM", "language_EN",
            "language_codeswtich", "practical_help", "edge_disclaimer"]

    print(f"\n{'='*70}")
    print(f"📊 ISLAMIC FINANCE LLM — EVALUATION RESULTS")
    print(f"{'='*70}")

    if ft:
        print(f"\n{'Category':<28} {'Base':>8} {'Fine-tuned':>12} {'Δ':>8}")
        print("─" * 60)
        for cat in cats:
            b = [r for r in base if r.category == cat]
            f = [r for r in ft if r.category == cat]
            if not b:
                continue
            bs = sum(r.quality_score for r in b) / len(b)
            fs = sum(r.quality_score for r in f) / len(f)
            d = fs - bs
            ds = f"+{d:.1%}" if d >= 0 else f"{d:.1%}"
            print(f"  {cat:<26} {bs:>8.1%} {fs:>12.1%} {ds:>8}")

        bo = sum(r.quality_score for r in base) / len(base)
        fo = sum(r.quality_score for r in ft) / len(ft)
        d = fo - bo
        ds = f"+{d:.1%}" if d >= 0 else f"{d:.1%}"
        print("─" * 60)
        print(f"  {'OVERALL':<26} {bo:>8.1%} {fo:>12.1%} {ds:>8}")

        # Specific metrics
        print(f"\n  Term Recall (Islamic finance terminology):")
        bt = sum(r.term_recall for r in base) / len(base)
        ft_ = sum(r.term_recall for r in ft) / len(ft)
        print(f"    Base      : {bt:.1%}")
        print(f"    Fine-tuned: {ft_:.1%}  (Δ {ft_-bt:+.1%})")

        print(f"\n  Forbidden terms avoided:")
        bf = sum(1 for r in base if r.forbidden_terms_found == 0) / len(base)
        ff = sum(1 for r in ft if r.forbidden_terms_found == 0) / len(ft)
        print(f"    Base      : {bf:.1%}")
        print(f"    Fine-tuned: {ff:.1%}  (Δ {ff-bf:+.1%})")

        print(f"\n  Language accuracy:")
        bl = sum(1 for r in base if r.lang_correct) / len(base)
        fl = sum(1 for r in ft if r.lang_correct) / len(ft)
        print(f"    Base      : {bl:.1%}")
        print(f"    Fine-tuned: {fl:.1%}  (Δ {fl-bl:+.1%})")
    else:
        print(f"\n{'Category':<28} {'Score':>8} {'Terms':>8} {'Lang':>6}")
        print("─" * 55)
        for cat in cats:
            cr = [r for r in base if r.category == cat]
            if not cr:
                continue
            avs = sum(r.quality_score for r in cr) / len(cr)
            avt = sum(r.term_recall for r in cr) / len(cr)
            avl = sum(1 for r in cr if r.lang_correct) / len(cr)
            print(f"  {cat:<26} {avs:>8.1%} {avt:>8.1%} {avl:>6.1%}")

    print(f"{'='*70}\n")


def save_results(results: list[Result], path: str) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump([asdict(r) for r in results], f, indent=2, ensure_ascii=False)
    print(f"  💾 Results saved: {path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["base", "finetuned", "compare"], default="compare")
    parser.add_argument("--model-path", default="outputs/final_model")
    parser.add_argument("--output-dir", default="evaluation/results")
    a = parser.parse_args()

    from unsloth import FastLanguageModel

    if a.mode in ["base", "compare"]:
        print("\n🔄 Loading base model...")
        bm, bt = FastLanguageModel.from_pretrained(
            "unsloth/Qwen2.5-1.5B-Instruct-bnb-4bit", max_seq_length=2048, load_in_4bit=True)
        base_r = run_benchmark(bm, bt, "Base Qwen2.5-1.5B")
        save_results(base_r, f"{a.output_dir}/base_results.json")

    if a.mode in ["finetuned", "compare"]:
        print(f"\n🔄 Loading fine-tuned model: {a.model_path}")
        from peft import PeftModel
        fm, ft_tok = FastLanguageModel.from_pretrained(
            "unsloth/Qwen2.5-1.5B-Instruct-bnb-4bit", max_seq_length=2048, load_in_4bit=True)
        fm = PeftModel.from_pretrained(fm, a.model_path)
        ft_r = run_benchmark(fm, ft_tok, "Fine-tuned (Islamic Finance)")
        save_results(ft_r, f"{a.output_dir}/finetuned_results.json")

    if a.mode == "compare":
        print_table(base_r, ft_r)
    elif a.mode == "base":
        print_table(base_r)
    else:
        print_table(ft_r)
