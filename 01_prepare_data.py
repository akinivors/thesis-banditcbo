"""
01_prepare_data.py — Clean, filter, and sample 100K records from meta_Electronics.json.

Run:
    python 01_prepare_data.py

Output files:
    data/products_100k.jsonl   — cleaned records with a 'text' field for embedding
    data/metadata_100k.csv     — flat metadata table (asin, brand, main_cat, price, year)

Steps:
    1. Parse raw JSONL line by line (memory-efficient)
    2. Clean all fields (HTML entities, price string, date year)
    3. Build embedding text: title + ". " + description
    4. Stratified sample to 100K across main_cat
    5. Print selectivity analysis so you know what filter distributions to expect
"""

import json
import re
import html
import csv
import random
from pathlib import Path
from collections import Counter, defaultdict

from config import (
    RAW_DATASET, CLEAN_JSONL, METADATA_CSV,
    DATA_DIR, SAMPLE_SIZE, RANDOM_SEED, MAX_TEXT_CHARS
)

random.seed(RANDOM_SEED)

# ── HTML / text cleaning helpers ───────────────────────────────────────────

def clean_str(s: str) -> str:
    """Decode HTML entities, strip tags, normalise whitespace."""
    if not s:
        return ""
    s = html.unescape(s)
    s = re.sub(r"<[^>]+>", " ", s)       # strip any remaining HTML tags
    s = re.sub(r"\s+", " ", s).strip()
    return s

def parse_price(raw: str) -> float | None:
    """Extract first numeric value from a price string like '$65.00'."""
    if not raw:
        return None
    m = re.search(r"[\d,]+\.?\d*", raw.replace(",", ""))
    if m:
        try:
            return float(m.group().replace(",", ""))
        except ValueError:
            pass
    return None

def parse_year(raw: str) -> int | None:
    """Extract a plausible 4-digit year (2000-2024) from a date string."""
    if not raw:
        return None
    m = re.search(r"\b(200[0-9]|201[0-9]|202[0-4])\b", raw)
    return int(m.group()) if m else None

def clean_main_cat(raw: str) -> str:
    """Return a clean main_cat value, or empty string for junk HTML entries."""
    cleaned = clean_str(raw)
    # Reject entries that look like HTML fragments (img tags, etc.)
    if cleaned.lower().startswith("<") or "img src" in cleaned.lower():
        return ""
    return cleaned

def build_text(title: str, description) -> str:
    """
    Combine title and description into a single embedding text.
    Description may be a list (join with space) or a plain string.
    Truncate to MAX_TEXT_CHARS to avoid extreme outliers.
    """
    if isinstance(description, list):
        description = " ".join(description)
    title = clean_str(title)
    description = clean_str(description)
    combined = f"{title}. {description}" if description else title
    return combined[:MAX_TEXT_CHARS]


# ── Main pipeline ──────────────────────────────────────────────────────────

def load_and_clean(path: Path):
    """
    Generator: parse each line of the raw JSONL, clean fields, yield dicts.
    Skips records without a usable title.
    """
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                r = json.loads(line)
            except json.JSONDecodeError:
                continue

            title = clean_str(r.get("title", ""))
            if not title:
                continue                          # unusable without a title

            brand    = clean_str(r.get("brand", ""))
            main_cat = clean_main_cat(r.get("main_cat", ""))
            price    = parse_price(r.get("price", ""))
            year     = parse_year(r.get("date", ""))
            asin     = r.get("asin", "").strip()
            text     = build_text(title, r.get("description", ""))

            # Skip records that produce an empty embedding text
            if len(text) < 10:
                continue

            yield {
                "asin":     asin,
                "text":     text,
                "title":    title,
                "brand":    brand,
                "main_cat": main_cat,
                "price":    price,
                "year":     year,
            }


def stratified_sample(records: list, n: int, key: str) -> list:
    """
    Sample n records with rough stratification over `key`.
    Groups with fewer than their proportional share contribute all their records;
    the shortfall is filled by oversampling from the largest groups.
    """
    groups = defaultdict(list)
    for r in records:
        groups[r.get(key) or "__UNKNOWN__"].append(r)

    total = len(records)
    sampled = []

    # First pass: proportional allocation
    remainder = []
    quota = {}
    for grp, items in groups.items():
        q = max(1, int(n * len(items) / total))
        quota[grp] = q
        random.shuffle(items)
        sampled.extend(items[:q])
        if len(items) > q:
            remainder.extend(items[q:])

    # Second pass: fill remaining slots from leftovers
    shortfall = n - len(sampled)
    if shortfall > 0 and remainder:
        random.shuffle(remainder)
        sampled.extend(remainder[:shortfall])

    random.shuffle(sampled)
    return sampled[:n]


def print_selectivity_report(records: list) -> None:
    """
    Print the distribution of brand and main_cat values so we know
    what selectivity zones are available for the experiment.
    """
    total = len(records)
    brand_counts   = Counter(r["brand"] for r in records if r["brand"])
    maincat_counts = Counter(r["main_cat"] for r in records if r["main_cat"])

    print(f"\n{'='*60}")
    print(f"SELECTIVITY REPORT  ({total:,} records)")
    print(f"{'='*60}")

    print(f"\n--- Top brand filters (selectivity = count / {total:,}) ---")
    for brand, cnt in brand_counts.most_common(20):
        sel = cnt / total
        zone = "COMMON" if sel > 0.20 else ("MEDIUM" if sel > 0.05 else "RARE")
        print(f"  [{zone:6s}] {brand:30s}  {cnt:6,}  ({100*sel:.2f}%)")

    print(f"\n--- All main_cat filters ---")
    for mc, cnt in maincat_counts.most_common():
        sel = cnt / total
        zone = "COMMON" if sel > 0.20 else ("MEDIUM" if sel > 0.05 else "RARE")
        print(f"  [{zone:6s}] {mc:35s}  {cnt:6,}  ({100*sel:.2f}%)")

    # Count how many brands fall in each zone
    rare   = sum(1 for _, c in brand_counts.items() if c/total <= 0.05)
    medium = sum(1 for _, c in brand_counts.items() if 0.05 < c/total <= 0.20)
    common = sum(1 for _, c in brand_counts.items() if c/total > 0.20)
    print(f"\nBrand zone summary: {rare} rare  |  {medium} medium  |  {common} common")
    print(f"{'='*60}\n")


def main():
    DATA_DIR.mkdir(parents=True, exist_ok=True)

    print(f"Loading and cleaning {RAW_DATASET} ...")
    print("(This may take ~1-2 minutes for 786K records)")

    all_records = []
    skipped = 0

    for i, rec in enumerate(load_and_clean(RAW_DATASET)):
        all_records.append(rec)
        if (i + 1) % 100_000 == 0:
            print(f"  Processed {i+1:,} records, kept {len(all_records):,} ...")

    total_raw = i + 1
    print(f"\nRaw records:   {total_raw:,}")
    print(f"After cleaning: {len(all_records):,}")
    print(f"Skipped (no title / too short text): {total_raw - len(all_records):,}")

    if len(all_records) < SAMPLE_SIZE:
        print(f"WARNING: only {len(all_records):,} valid records, less than target {SAMPLE_SIZE:,}.")
        sample = all_records
    else:
        print(f"\nStratified sampling {SAMPLE_SIZE:,} records over main_cat ...")
        sample = stratified_sample(all_records, SAMPLE_SIZE, key="main_cat")

    # Assign integer index (used as the vector ID in the FAISS/HNSW index)
    for idx, rec in enumerate(sample):
        rec["idx"] = idx

    # ── Save clean JSONL ──────────────────────────────────────────────────
    print(f"\nWriting {CLEAN_JSONL} ...")
    with open(CLEAN_JSONL, "w", encoding="utf-8") as f:
        for rec in sample:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    # ── Save metadata CSV ─────────────────────────────────────────────────
    print(f"Writing {METADATA_CSV} ...")
    fieldnames = ["idx", "asin", "brand", "main_cat", "price", "year", "title"]
    with open(METADATA_CSV, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(sample)

    print_selectivity_report(sample)
    print(f"Done. {len(sample):,} records saved.")
    print(f"  {CLEAN_JSONL}")
    print(f"  {METADATA_CSV}")


if __name__ == "__main__":
    main()
