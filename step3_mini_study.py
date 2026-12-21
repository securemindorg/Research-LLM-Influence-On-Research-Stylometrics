import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

OUT_DIR = "my_step3_mini_study"
os.makedirs(OUT_DIR, exist_ok=True)

print("Loading arxiv_metrics.csv...")
df = pd.read_csv("arxiv_metrics.csv", low_memory=False)

# Parse date column
date_col = next((c for c in ["pub_date", "month_ts", "date"] if c in df.columns), None)
if date_col is None:
    raise ValueError(f"No date column found. Columns: {list(df.columns)[:30]}")

df["pub_date"] = pd.to_datetime(df[date_col], errors="coerce")
df = df.dropna(subset=["pub_date"])

# Keep a clean, modern window (2018-01 onward) to reduce early-arXiv OCR artifacts
df = df[df["pub_date"] >= "2018-01-01"].copy()
if "alpha_char_ratio" in df.columns:
    df = df[df["alpha_char_ratio"] >= 0.70].copy()

df["month"] = df["pub_date"].dt.to_period("M").dt.to_timestamp()
cutoff = pd.Timestamp("2022-11-01")
df["period"] = np.where(df["pub_date"] < cutoff, "pre_2022_11", "post_2022_11")

# Authorship tiers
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

df["author_tier"] = df["author_count"].apply(author_tier)
df["is_cs"] = np.where(df["arxiv_primary_group"] == "cs", "CS", "Non-CS")

# Custom Derived Variables
# 1) LLM-to-Control Vocabulary Ratio (controls for general academic word density)
if {"llm_excess_words_per_1k", "control_words_per_1k"}.issubset(df.columns):
    df["llm_to_control_ratio"] = df["llm_excess_words_per_1k"] / (df["control_words_per_1k"] + 1.0)

# 2) Booster-to-Hedging Ratio (if both exist)
if {"booster_per_1k", "hedging_per_1k"}.issubset(df.columns):
    df["booster_to_hedge_ratio"] = df["booster_per_1k"] / (df["hedging_per_1k"] + 0.1)

# --- PLOT 1: Custom Derived Ratio by Authorship Tier ---
if "llm_to_control_ratio" in df.columns:
    tiers = ["1_solo", "2_3_small", "4_6_medium", "7plus_large"]
    sub = df[df["author_tier"].isin(tiers)]
    monthly = sub.groupby(["month", "author_tier"])["llm_to_control_ratio"].mean().unstack()
    monthly_roll = monthly.rolling(3, min_periods=1).mean()

    plt.figure(figsize=(10, 5.5))
    for t in tiers:
        if t in monthly_roll.columns:
            plt.plot(monthly_roll.index, monthly_roll[t], linewidth=2.2, label=t)
    plt.axvline(cutoff, color="black", linestyle="--", linewidth=1.2, label="2022-11 Cutoff")
    plt.title("Derived LLM-to-Control Vocabulary Ratio by Authorship Tier\n(alpha_char_ratio >= 0.70, 3-month rolling mean)", fontsize=12)
    plt.xlabel("Publication Month")
    plt.ylabel("Mean llm_excess / (control + 1)")
    plt.legend()
    plt.grid(alpha=0.25)
    plt.tight_layout()
    plt.savefig(os.path.join(OUT_DIR, "01_llm_to_control_ratio_by_tier.png"), dpi=200)
    plt.close()

# --- PLOT 2: Stylistic Co-Movement Correlation Heatmap (Post-2022) ---
candidate_cols = [
    "llm_excess_words_per_1k", "control_words_per_1k", "sentence_length_std",
    "hedging_per_1k", "booster_per_1k", "dash_per_1k", "semicolon_per_1k",
    "author_count", "ref_count", "doi_count", "arxiv_ref_count"
]
corr_cols = [c for c in candidate_cols if c in df.columns]
if len(corr_cols) >= 4:
    post_corr = df[df["period"] == "post_2022_11"][corr_cols].corr(method="spearman")
    fig, ax = plt.subplots(figsize=(9, 7.5))
    im = ax.imshow(post_corr.values, cmap="coolwarm", vmin=-0.6, vmax=0.6)
    ax.set_xticks(range(len(corr_cols)))
    ax.set_yticks(range(len(corr_cols)))
    ax.set_xticklabels(corr_cols, rotation=45, ha="right", fontsize=8.5)
    ax.set_yticklabels(corr_cols, fontsize=8.5)
    for i in range(len(corr_cols)):
        for j in range(len(corr_cols)):
            ax.text(j, i, f"{post_corr.iloc[i, j]:.2f}", ha="center", va="center", fontsize=7)
    fig.colorbar(im, ax=ax, shrink=0.8, label="Spearman rho")
    ax.set_title("Post-2022 Stylistic & Structural Co-Movement (Spearman Correlation)", fontsize=12)
    plt.tight_layout()
    plt.savefig(os.path.join(OUT_DIR, "02_stylistic_comovement_heatmap.png"), dpi=200)
    plt.close()

# --- PLOT 3: CS vs. Non-CS Trajectory (Controlling for Field-Mix) ---
if "llm_to_control_ratio" in df.columns:
    cs_monthly = df.groupby(["month", "is_cs"])["llm_to_control_ratio"].mean().unstack().rolling(3, min_periods=1).mean()
    plt.figure(figsize=(10, 5.2))
    for grp in cs_monthly.columns:
        plt.plot(cs_monthly.index, cs_monthly[grp], linewidth=2.4, label=grp)
    plt.axvline(cutoff, color="black", linestyle="--", linewidth=1.2, label="2022-11 Cutoff")
    plt.title("Derived LLM-to-Control Ratio: CS vs. Non-CS Papers\n(Controlling for CS field-mix growth)", fontsize=12)
    plt.xlabel("Publication Month")
    plt.ylabel("Mean llm_excess / (control + 1)")
    plt.legend()
    plt.grid(alpha=0.25)
    plt.tight_layout()
    plt.savefig(os.path.join(OUT_DIR, "03_cs_vs_non_cs_trajectory.png"), dpi=200)
    plt.close()

# --- SUMMARY TABLE ---
summary_cols = [c for c in ["llm_excess_words_per_1k", "control_words_per_1k", "llm_to_control_ratio",
                            "booster_to_hedge_ratio", "sentence_length_std", "hedging_per_1k", "booster_per_1k"]
                if c in df.columns]
summary = df.groupby(["is_cs", "author_tier", "period"])[summary_cols].agg(["mean", "median"]).round(4)
summary_path = os.path.join(OUT_DIR, "step3_summary_table.csv")
summary.to_csv(summary_path)

print(f"\nDone! Outputs saved to ./{OUT_DIR}/")
print("\n=== QUICK PREVIEW: CS vs NON-CS MEAN VALUES ===")
print(df.groupby(["is_cs", "period"])[summary_cols].mean().round(4))