"""
Data Validation & Quality Pipeline for Islamic Finance Dataset
Run after dataset_builder.py to filter, deduplicate, and split data.

Usage:
    python data/data_validation.py \
        --input data/raw_dataset.jsonl \
        --output-dir data/processed \
        --min-quality 0.6
"""
import json, hashlib, argparse, random
from pathlib import Path

ISLAMIC_TERMS = [
    "murabahah", "takaful", "riba", "zakat", "sukuk", "waqf", "wakaf",
    "mudharabah", "musharakah", "ijarah", "wadiah", "hibah", "tabarru",
    "nisab", "haul", "syariah", "shariah", "halal", "haram", "gharar",
    "pembiayaan", "keuntungan", "tawarruq", "wakalah", "ta'widh",
]

BM_MARKERS = ["anda", "saya", "boleh", "tidak", "untuk", "dengan", "yang",
               "kepada", "adalah", "ini", "itu", "juga", "atau", "pada",
               "terima", "maaf", "mohon", "maklumat", "perlu", "kami"]

def score_sample(sample: dict) -> tuple[float, list[str]]:
    issues, score = [], 1.0
    inst = sample.get("instruction", "")
    out = sample.get("output", "")
    full = (inst + " " + out).lower()

    if len(inst) < 15: issues.append("instruction_too_short"); score -= 0.3
    if len(out) < 50: issues.append("output_too_short"); score -= 0.3
    if len(out) > 3000: issues.append("output_too_long"); score -= 0.1

    # Check for Islamic finance content
    has_islamic = any(t in full for t in ISLAMIC_TERMS)
    if not has_islamic: issues.append("no_islamic_terms"); score -= 0.2

    # Check language presence
    has_bm = any(f" {m} " in f" {full} " for m in BM_MARKERS)
    has_en = any(w in full for w in ["the", "and", "for", "you", "bank", "please"])
    if not has_bm and not has_en: issues.append("no_recognisable_language"); score -= 0.3

    # Detect placeholder/unhelpful content
    bad = ["sample response", "replace with", "placeholder", "i cannot help", "as an ai"]
    if any(b in out.lower() for b in bad): issues.append("placeholder_content"); score -= 0.6

    return max(0.0, score), issues

def deduplicate(samples: list[dict]) -> list[dict]:
    seen, unique = set(), []
    for s in samples:
        fp = hashlib.md5(s["instruction"].lower()[:100].encode()).hexdigest()
        if fp not in seen:
            seen.add(fp)
            unique.append(s)
    removed = len(samples) - len(unique)
    if removed > 0:
        print(f"  🔍 Deduplication: removed {removed} near-duplicates")
    return unique

def validate_dataset(input_path, output_dir, min_quality=0.6,
                     train_ratio=0.85, val_ratio=0.10, seed=42):
    random.seed(seed)
    input_path, output_dir = Path(input_path), Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    print(f"\n📊 Islamic Finance Dataset Validation")
    print(f"   Input: {input_path} | Min quality: {min_quality}\n")

    raw = []
    with open(input_path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                try: raw.append(json.loads(line))
                except: pass
    print(f"  📥 Loaded {len(raw)} raw samples")

    passed, failed = [], []
    for s in raw:
        score, issues = score_sample(s)
        if score >= min_quality:
            passed.append(s)
        else:
            failed.append((s, issues))
    print(f"  ✅ Passed: {len(passed)} | ❌ Failed: {len(failed)}")

    cleaned = deduplicate(passed)
    for s in cleaned:
        s.pop("_quality_score", None)
        s.pop("_issues", None)
    random.shuffle(cleaned)

    n = len(cleaned)
    n_train = int(n * train_ratio)
    n_val = int(n * val_ratio)
    splits = {
        "train": cleaned[:n_train],
        "val": cleaned[n_train:n_train + n_val],
        "test": cleaned[n_train + n_val:],
    }
    print(f"\n  📂 Splits — Train: {len(splits['train'])} | Val: {len(splits['val'])} | Test: {len(splits['test'])}")

    for name, data in splits.items():
        path = output_dir / f"{name}.jsonl"
        with open(path, "w", encoding="utf-8") as f:
            for item in data:
                f.write(json.dumps({"instruction": item["instruction"],
                                     "input": item.get("input", ""),
                                     "output": item["output"]},
                                    ensure_ascii=False) + "\n")
        print(f"    Saved {name}.jsonl ({len(data)} samples)")

    with open(output_dir / "stats.json", "w") as f:
        json.dump({"raw": len(raw), "passed": len(passed), "cleaned": len(cleaned),
                   "train": len(splits["train"]), "val": len(splits["val"]),
                   "test": len(splits["test"])}, f, indent=2)
    print(f"\n✅ Done! Stats saved to {output_dir}/stats.json")

if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--input", default="data/raw_dataset.jsonl")
    p.add_argument("--output-dir", default="data/processed")
    p.add_argument("--min-quality", type=float, default=0.6)
    a = p.parse_args()
    validate_dataset(a.input, a.output_dir, a.min_quality)
