import pandas as pd
import numpy as np

# Load dataset
df = pd.read_csv("arxiv_metrics.csv", low_memory=False)
print("Total rows:", len(df))

# Auto-detect date column
date_col = next((c for c in ["month_ts", "pub_date", "date", "submitted_date", "created"] if c in df.columns), None)
if date_col is None:
    print("Available columns:", list(df.columns))
    raise ValueError("No standard date column found. Update `date_col` above.")

print(f"Using date column: {date_col}")
df["parsed_date"] = pd.to_datetime(df[date_col], errors="coerce")
df = df.dropna(subset=["parsed_date"])

cutoff = pd.Timestamp("2022-11-01")
df["period"] = np.where(df["parsed_date"] < cutoff, "pre_2022_11", "post_2022_11")

# Define authorship tiers
def author_tier(n):
    if pd.isna(n):
        return "missing"
    if n <= 1:
        return "1_solo"
    elif n <= 3:
        return "2_3_small"
    elif n <= 6:
        return "4_6_medium"
    return "7plus_large"

if "author_count" in df.columns:
    df["author_tier"] = df["author_count"].apply(author_tier)

# Key metrics to audit (only keep columns that exist)
noise_cols = [
    c for c in [
        "alpha_char_ratio", "digit_char_ratio", "symbol_char_ratio",
        "non_ascii_ratio", "single_char_token_ratio"
    ] if c in df.columns
]
style_cols = [
    c for c in [
        "llm_excess_words_per_1k", "control_words_per_1k",
        "sentence_length_std", "flesch_reading_ease"
    ] if c in df.columns
]

print("\n=== 1. OVERALL EXTRACTION NOISE (PRE vs POST) ===")
if noise_cols:
    print(df.groupby("period")[noise_cols].median().round(4))
else:
    print("None of the expected noise columns found.")

print("\n=== 2. ALPHA-RATIO SENSITIVITY CHECK (MEDIAN STYLE METRICS) ===")
if "alpha_char_ratio" in df.columns and style_cols:
    for thresh in [0.0, 0.70, 0.80]:
        sub = df[df["alpha_char_ratio"] >= thresh]
        print(f"\n-- min_alpha_ratio >= {thresh} (n={len(sub):,}, {len(sub)/len(df):.1%} kept) --")
        print(sub.groupby("period")[style_cols].median().round(3))

print("\n=== 3. DISCIPLINE MIX SHIFT (SHARE OF PAPERS PRE vs POST) ===")
if "arxiv_primary_group" in df.columns:
    mix = pd.crosstab(df["arxiv_primary_group"], df["period"], normalize="columns") * 100
    if "post_2022_11" in mix.columns and "pre_2022_11" in mix.columns:
        mix["delta_pp"] = mix["post_2022_11"] - mix["pre_2022_11"]
        print(mix.sort_values("delta_pp", ascending=False).head(10).round(2))
    else:
        print(mix.round(2))

print("\n=== 4. AUTHORSHIP TIER SHIFT (SHARE & STYLE METRICS) ===")
if "author_tier" in df.columns:
    print((pd.crosstab(df["author_tier"], df["period"], normalize="columns") * 100).round(2))
    if style_cols:
        print("\nMedian style metrics by author tier & period:")
        print(df.groupby(["author_tier", "period"])[style_cols].median().round(3))