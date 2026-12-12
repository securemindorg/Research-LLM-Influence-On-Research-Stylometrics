#!/usr/bin/env python3
"""
Pass 3C: Feature Heatmaps, Correlation Shifts, Rolling Cutoffs & ECDFs
======================================================================

Standalone plotting script implementing heatmaps, correlation-change matrices,
discipline-by-metric shift heatmaps, year-by-month seasonality heatmaps,
rolling candidate-cutoff Cohen's d curves, 2D joint density contour shifts,
CS vs. non-CS structural/coding-agent panels, and pre/post ECDFs.

Dependencies:
    pip install pandas numpy matplotlib scipy

Usage:
    python plot_heatmaps_and_diagnostics.py \\
        --metrics-csv arxiv_metrics.csv \\
        --refs-csv ref_validation.csv \\
        --cutoff-date 2022-11 \\
        --output-dir heatmap_plots
"""

import argparse
import math
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple
import warnings

from matplotlib.lines import Line2D
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np
import pandas as pd

import matplotlib

matplotlib.use("Agg")
import matplotlib.dates as mdates

try:
    from scipy.stats import gaussian_kde
except ImportError:
    gaussian_kde = None

warnings.filterwarnings("ignore", category=RuntimeWarning)


# ---------------------------------------------------------------------------
# Styling, Milestones & Metric Registry
# ---------------------------------------------------------------------------

PALETTE = {
    "primary": "#1f5a99",
    "secondary": "#d95f02",
    "tertiary": "#1b9e77",
    "quaternary": "#7570b3",
    "accent": "#e7298a",
    "muted": "#666666",
    "cutoff": "#c0392b",
    "pre": "#2c7bb6",
    "post": "#d7191c",
}

DEFAULT_MILESTONES: List[Dict[str, str]] = [
    {
        "key": "grammarly_release",
        "label": "Grammarly Release",
        "date": "2009-07",
        "color": "#00838f",
        "linestyle": "-.",
    },
    {
        "key": "grammarly_adoption",
        "label": "Grammarly Wide Adoption",
        "date": "2016-01",
        "color": "#00695c",
        "linestyle": "--",
    },
    {
        "key": "writelatex_release",
        "label": "WriteLaTeX Release",
        "date": "2014-01",
        "color": "#8e24aa",
        "linestyle": ":",
    },
    {
        "key": "overleaf_release",
        "label": "Overleaf Launch",
        "date": "2018-09",
        "color": "#5e35b1",
        "linestyle": "-.",
    },
    {
        "key": "claude_code_release",
        "label": "Claude Code 1st Release",
        "date": "2025-02",
        "color": "#ef6c00",
        "linestyle": "--",
    },
]

METRIC_LABELS: Dict[str, str] = {
    "fre": "FRE (Readability)",
    "fkgl": "FKGL (Grade)",
    "cli": "CLI Index",
    "fog": "Gunning Fog",
    "mattr_100": "MATTR-100 (Lexical Div.)",
    "yules_k": "Yule's K",
    "hapax_ratio": "Hapax Ratio",
    "shannon_char_entropy": "Char Entropy",
    "shannon_word_entropy": "Word Entropy",
    "avg_sentence_length": "Avg Sent. Len",
    "sentence_length_std": "Sent. Len SD (Burst)",
    "sentence_length_iqr": "Sent. Len IQR",
    "passive_voice_ratio": "Passive Voice",
    "hedging_per_1k": "Hedging / 1k",
    "booster_per_1k": "Boosters / 1k",
    "dash_per_1k": "Dashes / 1k",
    "semicolon_per_1k": "Semicolons / 1k",
    "llm_excess_words_per_1k": "LLM Excess / 1k",
    "control_words_per_1k": "Control Words / 1k",
    "abstract_fre": "Abstract FRE",
    "abstract_mattr_100": "Abstract MATTR-100",
    "author_count": "Authors",
    "page_count": "Pages",
    "word_count": "Body Words",
    "has_code_url": "Code URL Share",
    "has_appendix": "Appendix Share",
    "has_acknowledgments": "Ack. Share",
    "has_limitations_or_ethics": "Lim./Ethics Share",
    "figure_mention_count": "Figure Mentions",
    "table_mention_count": "Table Mentions",
    "ref_count": "Ref Count",
    "ref_mean_age": "Ref Mean Age",
    "ref_future_year_flags": "Future Ref Flags",
    "ref_malformed_doi_flags": "Malformed DOI Flags",
    "ref_validity_rate": "Ref Validity Rate",
    "ref_invalid_rate": "Ref Invalid Rate",
    "doi_valid_rate": "DOI Valid Rate",
    "arxiv_valid_rate": "arXiv Valid Rate",
    "entry_verified_rate": "Entry Verified Rate",
    "has_any_invalid_ref": ">=1 Invalid Ref Share",
    "mean_match_score": "Mean Match Score",
}

NUMERIC_COLS_P1 = [
    "pub_year",
    "pub_month",
    "page_count",
    "word_count",
    "alpha_char_ratio",
    "single_char_token_ratio",
    "avg_sentence_length",
    "sentence_length_std",
    "sentence_length_iqr",
    "fre",
    "fkgl",
    "cli",
    "fog",
    "mattr_100",
    "yules_k",
    "hapax_ratio",
    "shannon_char_entropy",
    "shannon_word_entropy",
    "passive_voice_ratio",
    "hedging_per_1k",
    "booster_per_1k",
    "dash_per_1k",
    "semicolon_per_1k",
    "llm_excess_words_per_1k",
    "control_words_per_1k",
    "abstract_fre",
    "abstract_fkgl",
    "abstract_mattr_100",
    "abstract_passive_ratio",
    "author_count",
    "has_code_url",
    "has_appendix",
    "has_acknowledgments",
    "has_limitations_or_ethics",
    "figure_mention_count",
    "table_mention_count",
    "ref_count",
    "doi_count",
    "arxiv_ref_count",
    "ref_future_year_flags",
    "ref_malformed_doi_flags",
    "ref_mean_age",
]

NUMERIC_COLS_P2 = [
    "pub_year",
    "ref_count",
    "dois_checked",
    "dois_valid",
    "dois_invalid",
    "dois_error",
    "doi_valid_rate",
    "arxiv_refs_checked",
    "arxiv_refs_valid",
    "arxiv_refs_invalid",
    "arxiv_refs_error",
    "arxiv_valid_rate",
    "entries_checked",
    "entries_verified",
    "entries_unverified",
    "entries_error",
    "entry_verified_rate",
    "total_checked",
    "total_valid",
    "total_invalid",
    "total_error",
    "ref_validity_rate",
    "ref_invalid_rate",
    "has_any_invalid_ref",
    "mean_match_score",
]


def configure_matplotlib(dpi: int = 180) -> None:
    plt.rcParams.update(
        {
            "figure.dpi": dpi,
            "savefig.dpi": dpi,
            "figure.facecolor": "white",
            "axes.facecolor": "#fbfcfd",
            "axes.edgecolor": "#cccccc",
            "axes.linewidth": 0.8,
            "axes.grid": True,
            "grid.color": "#e5e8ec",
            "grid.linestyle": "-",
            "grid.linewidth": 0.6,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "font.size": 9.8,
            "axes.titlesize": 11.2,
            "axes.titleweight": "bold",
            "axes.labelsize": 9.8,
            "legend.fontsize": 8.5,
            "legend.frameon": True,
            "legend.facecolor": "white",
            "legend.edgecolor": "#dddddd",
            "xtick.labelsize": 8.6,
            "ytick.labelsize": 8.6,
        }
    )


def build_milestones(args: Optional[argparse.Namespace] = None) -> List[Dict[str, Any]]:
    if args is not None and getattr(args, "no_milestones", False):
        return []
    overrides = {
        "grammarly_release": getattr(args, "grammarly_release", None) if args else None,
        "grammarly_adoption": getattr(args, "grammarly_adoption", None) if args else None,
        "writelatex_release": getattr(args, "writelatex_date", None) if args else None,
        "overleaf_release": getattr(args, "overleaf_date", None) if args else None,
        "claude_code_release": getattr(args, "claude_code_date", None) if args else None,
    }
    out: List[Dict[str, Any]] = []
    for item in DEFAULT_MILESTONES:
        d_str = overrides.get(item["key"]) or item["date"]
        try:
            ts = pd.to_datetime(str(d_str)[:7], format="%Y-%m")
        except Exception:
            continue
        out.append({**item, "date_str": ts.strftime("%Y-%m"), "ts": ts})
    return out


def milestone_legend_handles(
    milestones: Optional[Sequence[Dict[str, Any]]] = None,
    cutoff_ts: Optional[pd.Timestamp] = None,
) -> List[Line2D]:
    handles: List[Line2D] = []
    if cutoff_ts is not None:
        handles.append(
            Line2D(
                [0],
                [0],
                color=PALETTE["cutoff"],
                linestyle="--",
                linewidth=1.4,
                label=f"Cutoff ({cutoff_ts.strftime('%Y-%m')})",
            )
        )
    if milestones:
        for ms in milestones:
            handles.append(
                Line2D(
                    [0],
                    [0],
                    color=ms["color"],
                    linestyle=ms["linestyle"],
                    linewidth=1.35,
                    alpha=0.9,
                    label=f"{ms['label']} ({ms['date_str']})",
                )
            )
    return handles


def _attach_milestone_key(
    fig: plt.Figure,
    milestones: Optional[Sequence[Dict[str, Any]]] = None,
    cutoff_ts: Optional[pd.Timestamp] = None,
    y_anchor: float = -0.05,
) -> None:
    handles = milestone_legend_handles(milestones=milestones, cutoff_ts=cutoff_ts)
    if not handles:
        return
    fig.legend(
        handles=handles,
        loc="upper center",
        bbox_to_anchor=(0.5, y_anchor),
        ncol=min(len(handles), 3),
        fontsize=8.5,
        frameon=True,
        facecolor="white",
        edgecolor="#cccccc",
        title="Vertical Line Key (Milestones & Cutoff)",
        title_fontsize=9.0,
    )


def _format_date_axis(ax: plt.Axes) -> None:
    locator = mdates.AutoDateLocator(minticks=4, maxticks=10)
    ax.xaxis.set_major_locator(locator)
    ax.xaxis.set_major_formatter(mdates.ConciseDateFormatter(locator))


def _draw_milestones_and_cutoff(
    ax: plt.Axes,
    cutoff_ts: Optional[pd.Timestamp],
    milestones: Optional[Sequence[Dict[str, Any]]] = None,
    shade_post: bool = True,
) -> None:
    xlim = ax.get_xlim()
    if cutoff_ts is not None:
        c_num = mdates.date2num(cutoff_ts)
        ax.axvline(
            cutoff_ts,
            color=PALETTE["cutoff"],
            linestyle="--",
            linewidth=1.4,
            alpha=0.9,
            zorder=5,
        )
        if shade_post and xlim[1] > c_num:
            ax.axvspan(c_num, xlim[1], color=PALETTE["cutoff"], alpha=0.045, zorder=0)
    if milestones:
        for ms in milestones:
            m_num = mdates.date2num(ms["ts"])
            if xlim[0] <= m_num <= xlim[1]:
                ax.axvline(
                    ms["ts"],
                    color=ms["color"],
                    linestyle=ms["linestyle"],
                    linewidth=1.3,
                    alpha=0.88,
                    zorder=4,
                )


def _save_fig(
    fig: plt.Figure,
    out_dir: Path,
    name: str,
    fmt: str,
    milestones: Optional[Sequence[Dict[str, Any]]] = None,
    cutoff_ts: Optional[pd.Timestamp] = None,
    include_key: bool = True,
    bottom_pad: float = 0.05,
) -> None:
    fig.tight_layout(rect=[0, bottom_pad, 1, 1])
    if include_key and (milestones or cutoff_ts is not None):
        _attach_milestone_key(
            fig, milestones=milestones, cutoff_ts=cutoff_ts, y_anchor=-bottom_pad
        )
    out_path = out_dir / f"{name}.{fmt}"
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved {out_path.name}")


# ---------------------------------------------------------------------------
# Data Loading & Helpers
# ---------------------------------------------------------------------------


def parse_pub_month_ts(series: pd.Series) -> pd.Series:
    return pd.to_datetime(
        series.astype(str).str.slice(0, 7), format="%Y-%m", errors="coerce"
    )


def _clean_cols(df: pd.DataFrame, cols: Sequence[str]) -> pd.DataFrame:
    for c in cols:
        if c in df.columns:
            df[c] = pd.to_numeric(df[c], errors="coerce").astype("float32")
    return df


def _filter_df(
    df: pd.DataFrame,
    start_date: Optional[str],
    end_date: Optional[str],
    groups: Optional[set],
) -> pd.DataFrame:
    df = df.dropna(subset=["month_ts"]).copy()
    if start_date:
        df = df[df["month_ts"] >= pd.to_datetime(start_date[:7], format="%Y-%m")]
    if end_date:
        df = df[df["month_ts"] <= pd.to_datetime(end_date[:7], format="%Y-%m")]
    if groups and "arxiv_primary_group" in df.columns:
        df = df[df["arxiv_primary_group"].astype(str).str.lower().isin(groups)]
    return df


def load_pass1(
    path: str,
    min_words: int = 300,
    min_alpha_ratio: float = 0.0,
    start_date: Optional[str] = None,
    end_date: Optional[str] = None,
    groups: Optional[set] = None,
    deduplicate: bool = True,
) -> pd.DataFrame:
    df = pd.read_csv(path, low_memory=False)
    if deduplicate and {"archive_name", "member_name"}.issubset(df.columns):
        df = df.drop_duplicates(subset=["archive_name", "member_name"], keep="last")
    if "status" in df.columns:
        df = df[df["status"] == "ok"].copy()
    df = _clean_cols(df, NUMERIC_COLS_P1)
    if "word_count" in df.columns and min_words > 0:
        df = df[df["word_count"] >= min_words]
    if "alpha_char_ratio" in df.columns and min_alpha_ratio > 0:
        df = df[df["alpha_char_ratio"] >= min_alpha_ratio]
    if "arxiv_primary_group" in df.columns:
        df["arxiv_primary_group"] = (
            df["arxiv_primary_group"]
            .fillna("unknown")
            .astype(str)
            .str.strip()
            .replace({"": "unknown", "nan": "unknown"})
        )
    else:
        df["arxiv_primary_group"] = "unknown"
    df["month_ts"] = parse_pub_month_ts(df["pub_date"])
    df = _filter_df(df, start_date, end_date, groups)
    if "fre" in df.columns:
        df.loc[(df["fre"] < -150) | (df["fre"] > 130), "fre"] = np.nan
    if "yules_k" in df.columns:
        df.loc[(df["yules_k"] < 0) | (df["yules_k"] > 1000), "yules_k"] = np.nan
    return df


def load_pass2(
    path: str,
    min_refs_checked: int = 1,
    start_date: Optional[str] = None,
    end_date: Optional[str] = None,
    groups: Optional[set] = None,
    deduplicate: bool = True,
) -> pd.DataFrame:
    df = pd.read_csv(path, low_memory=False)
    if deduplicate and {"archive_name", "member_name"}.issubset(df.columns):
        df = df.drop_duplicates(subset=["archive_name", "member_name"], keep="last")
    if "status" in df.columns:
        df = df[df["status"] == "ok"].copy()
    df = _clean_cols(df, NUMERIC_COLS_P2)
    if "total_checked" in df.columns and min_refs_checked > 0:
        df = df[df["total_checked"] >= min_refs_checked]
    if "arxiv_primary_group" in df.columns:
        df["arxiv_primary_group"] = (
            df["arxiv_primary_group"]
            .fillna("unknown")
            .astype(str)
            .str.strip()
            .replace({"": "unknown", "nan": "unknown"})
        )
    else:
        df["arxiv_primary_group"] = "unknown"
    df["month_ts"] = parse_pub_month_ts(df["pub_date"])
    return _filter_df(df, start_date, end_date, groups)


def join_p1_p2(df1: pd.DataFrame, df2: pd.DataFrame) -> pd.DataFrame:
    p2_cols = [c for c in df2.columns if c not in df1.columns]
    if {"archive_name", "member_name"}.issubset(df1.columns) and {
        "archive_name",
        "member_name",
    }.issubset(df2.columns):
        return pd.merge(
            df1,
            df2[["archive_name", "member_name"] + p2_cols],
            on=["archive_name", "member_name"],
            how="inner",
        )
    if "arxiv_id" in df1.columns and "arxiv_id" in df2.columns:
        return pd.merge(df1, df2[["arxiv_id"] + p2_cols], on="arxiv_id", how="inner")
    return pd.DataFrame()


def _bin_series(df: pd.DataFrame, freq: str) -> pd.Series:
    if freq == "QS":
        return df["month_ts"].dt.to_period("Q").dt.to_timestamp()
    return df["month_ts"]


def _cohens_d(pre: np.ndarray, post: np.ndarray) -> float:
    n1, n2 = len(pre), len(post)
    if n1 < 10 or n2 < 10:
        return np.nan
    s1, s2 = float(np.std(pre, ddof=1)), float(np.std(post, ddof=1))
    pooled_var = (((n1 - 1) * s1**2) + ((n2 - 1) * s2**2)) / max(1, n1 + n2 - 2)
    pooled_sd = math.sqrt(max(pooled_var, 1e-12))
    return (float(np.mean(post)) - float(np.mean(pre))) / pooled_sd


# ---------------------------------------------------------------------------
# Heatmap & Diagnostic Plots
# ---------------------------------------------------------------------------


def plot_01_feature_by_year_heatmap(
    df1: Optional[pd.DataFrame],
    df2: Optional[pd.DataFrame],
    cutoff_ts: pd.Timestamp,
    out_dir: Path,
    args: argparse.Namespace,
    milestones: Sequence[Dict[str, Any]],
) -> None:
    """Z-scored feature-by-year heatmap across key stylometric & validation metrics."""
    candidates_p1 = [
        "llm_excess_words_per_1k",
        "control_words_per_1k",
        "fre",
        "fkgl",
        "mattr_100",
        "yules_k",
        "shannon_char_entropy",
        "sentence_length_std",
        "passive_voice_ratio",
        "hedging_per_1k",
        "booster_per_1k",
        "dash_per_1k",
        "author_count",
        "page_count",
        "has_code_url",
        "has_limitations_or_ethics",
        "ref_count",
        "ref_mean_age",
    ]
    candidates_p2 = [
        "ref_validity_rate",
        "ref_invalid_rate",
        "doi_valid_rate",
        "entry_verified_rate",
        "has_any_invalid_ref",
        "mean_match_score",
    ]

    series_map: Dict[str, pd.Series] = {}
    if df1 is not None and not df1.empty:
        yr1 = df1["month_ts"].dt.year
        for col in candidates_p1:
            if col in df1.columns:
                grp = df1.groupby(yr1)[col].mean()
                if len(grp) >= 3:
                    series_map[METRIC_LABELS.get(col, col)] = grp

    if df2 is not None and not df2.empty:
        yr2 = df2["month_ts"].dt.year
        for col in candidates_p2:
            if col in df2.columns:
                grp = df2.groupby(yr2)[col].mean()
                if len(grp) >= 3:
                    series_map[METRIC_LABELS.get(col, col)] = grp

    if not series_map:
        return

    mat = pd.DataFrame(series_map).T.sort_index(axis=1)
    # Row-wise z-score across years so each metric is on a comparable scale
    row_means = mat.mean(axis=1)
    row_stds = mat.std(axis=1).replace(0, np.nan)
    z_mat = mat.sub(row_means, axis=0).div(row_stds, axis=0).clip(-2.5, 2.5)

    fig, ax = plt.subplots(figsize=(max(11.0, 0.65 * len(z_mat.columns) + 3.5), max(6.5, 0.36 * len(z_mat) + 2.0)))
    im = ax.imshow(z_mat.to_numpy(), aspect="auto", cmap="coolwarm", vmin=-2.5, vmax=2.5)

    ax.set_xticks(np.arange(len(z_mat.columns)))
    ax.set_xticklabels([str(int(c)) for c in z_mat.columns], rotation=45, ha="right")
    ax.set_yticks(np.arange(len(z_mat.index)))
    ax.set_yticklabels(z_mat.index)
    ax.set_xlabel("Publication Year")
    ax.set_title("Row-Normalized (Z-Score) Feature Trajectory Across Years")
    ax.grid(False)

    cbar = fig.colorbar(im, ax=ax, shrink=0.85, pad=0.02)
    cbar.set_label("Z-Score (Within-Metric)")

    _save_fig(
        fig,
        out_dir,
        "01_feature_by_year_heatmap",
        args.format,
        milestones=milestones,
        cutoff_ts=cutoff_ts,
        include_key=False,
    )


def plot_02_correlation_and_delta_r_heatmaps(
    df1: Optional[pd.DataFrame],
    df2: Optional[pd.DataFrame],
    cutoff_ts: pd.Timestamp,
    out_dir: Path,
    args: argparse.Namespace,
    milestones: Sequence[Dict[str, Any]],
) -> None:
    """Spearman correlation matrix and post-minus-pre correlation shift (delta r)."""
    base = join_p1_p2(df1, df2) if (df1 is not None and not df1.empty and df2 is not None and not df2.empty) else df1
    if base is None or base.empty:
        return

    cols = [
        c
        for c in [
            "llm_excess_words_per_1k",
            "control_words_per_1k",
            "fre",
            "fkgl",
            "mattr_100",
            "sentence_length_std",
            "passive_voice_ratio",
            "dash_per_1k",
            "author_count",
            "has_code_url",
            "ref_invalid_rate",
            "mean_match_score",
        ]
        if c in base.columns
    ]
    if len(cols) < 3:
        return

    sub = base[["month_ts"] + cols].dropna()
    if len(sub) < 40:
        return

    r_all = sub[cols].corr(method="spearman")
    pre = sub[sub["month_ts"] < cutoff_ts][cols]
    post = sub[sub["month_ts"] >= cutoff_ts][cols]

    labels = [METRIC_LABELS.get(c, c) for c in cols]
    has_delta = len(pre) >= 20 and len(post) >= 20

    if has_delta:
        delta_r = post.corr(method="spearman") - pre.corr(method="spearman")
        fig, axes = plt.subplots(1, 2, figsize=(16.5, 7.2))
        fig.suptitle(
            f"Spearman Correlations & Pre/Post Shift (Δρ = Post − Pre {cutoff_ts.strftime('%Y-%m')})",
            fontsize=13.5,
            fontweight="bold",
            y=1.01,
        )

        im0 = axes[0].imshow(r_all.to_numpy(), cmap="RdBu_r", vmin=-1.0, vmax=1.0)
        axes[0].set_title("Overall Spearman Correlation (ρ)")
        axes[0].grid(False)
        fig.colorbar(im0, ax=axes[0], shrink=0.82)

        im1 = axes[1].imshow(delta_r.to_numpy(), cmap="PuOr_r", vmin=-0.4, vmax=0.4)
        axes[1].set_title("Correlation Shift (ρ_post − ρ_pre)")
        axes[1].grid(False)
        fig.colorbar(im1, ax=axes[1], shrink=0.82)

        for ax in axes:
            ax.set_xticks(np.arange(len(labels)))
            ax.set_xticklabels(labels, rotation=45, ha="right", fontsize=8.2)
            ax.set_yticks(np.arange(len(labels)))
            ax.set_yticklabels(labels, fontsize=8.2)
    else:
        fig, ax = plt.subplots(figsize=(9.5, 8.0))
        im = ax.imshow(r_all.to_numpy(), cmap="RdBu_r", vmin=-1.0, vmax=1.0)
        ax.set_xticks(np.arange(len(labels)))
        ax.set_xticklabels(labels, rotation=45, ha="right", fontsize=8.5)
        ax.set_yticks(np.arange(len(labels)))
        ax.set_yticklabels(labels, fontsize=8.5)
        ax.set_title("Overall Spearman Correlation Matrix (ρ)")
        ax.grid(False)
        fig.colorbar(im, ax=ax, shrink=0.85)

    _save_fig(
        fig,
        out_dir,
        "02_correlation_and_delta_r_heatmaps",
        args.format,
        milestones=milestones,
        cutoff_ts=cutoff_ts,
        include_key=False,
    )


def plot_03_discipline_by_metric_effect_heatmap(
    df1: Optional[pd.DataFrame],
    df2: Optional[pd.DataFrame],
    cutoff_ts: pd.Timestamp,
    out_dir: Path,
    args: argparse.Namespace,
    milestones: Sequence[Dict[str, Any]],
) -> None:
    """Discipline x metric heatmap of before/after Cohen's d."""
    src = df1 if (df1 is not None and not df1.empty) else df2
    if src is None or src.empty or "arxiv_primary_group" not in src.columns:
        return

    grp_counts = src["arxiv_primary_group"].value_counts()
    grp_counts = grp_counts[grp_counts.index != "unknown"]
    groups = list(grp_counts.head(8).index)
    if not groups:
        return

    metric_candidates = [
        "llm_excess_words_per_1k",
        "control_words_per_1k",
        "fre",
        "fkgl",
        "mattr_100",
        "sentence_length_std",
        "passive_voice_ratio",
        "dash_per_1k",
        "has_code_url",
        "has_limitations_or_ethics",
        "ref_count",
        "ref_invalid_rate",
    ]
    metrics = [c for c in metric_candidates if c in src.columns]
    if not metrics:
        return

    pre_mask = src["month_ts"] < cutoff_ts
    post_mask = src["month_ts"] >= cutoff_ts

    grid = np.full((len(groups), len(metrics)), np.nan, dtype=np.float64)
    for i, g in enumerate(groups):
        g_mask = src["arxiv_primary_group"] == g
        for j, m in enumerate(metrics):
            pre_v = src.loc[g_mask & pre_mask, m].dropna().to_numpy(dtype=np.float64)
            post_v = src.loc[g_mask & post_mask, m].dropna().to_numpy(dtype=np.float64)
            grid[i, j] = _cohens_d(pre_v, post_v)

    if np.all(np.isnan(grid)):
        return

    fig, ax = plt.subplots(figsize=(max(11.0, 0.9 * len(metrics) + 3.0), max(5.5, 0.65 * len(groups) + 2.0)))
    im = ax.imshow(grid, cmap="RdBu_r", vmin=-0.8, vmax=0.8, aspect="auto")

    ax.set_xticks(np.arange(len(metrics)))
    ax.set_xticklabels([METRIC_LABELS.get(m, m) for m in metrics], rotation=40, ha="right", fontsize=8.5)
    ax.set_yticks(np.arange(len(groups)))
    ax.set_yticklabels([f"{g} (n={int(grp_counts[g]):,})" for g in groups], fontsize=9.0)
    ax.set_title(f"Pre vs. Post {cutoff_ts.strftime('%Y-%m')} Shift (Cohen's d) by Discipline & Metric")
    ax.grid(False)

    for i in range(len(groups)):
        for j in range(len(metrics)):
            val = grid[i, j]
            if not np.isnan(val):
                ax.text(j, i, f"{val:+.2f}", ha="center", va="center", fontsize=7.6, color="#111111")

    cbar = fig.colorbar(im, ax=ax, shrink=0.85, pad=0.02)
    cbar.set_label("Cohen's d (Post − Pre)")

    _save_fig(
        fig,
        out_dir,
        "03_discipline_by_metric_effect_heatmap",
        args.format,
        milestones=milestones,
        cutoff_ts=cutoff_ts,
        include_key=False,
    )


def plot_04_year_month_seasonality_heatmap(
    df1: Optional[pd.DataFrame],
    df2: Optional[pd.DataFrame],
    cutoff_ts: pd.Timestamp,
    out_dir: Path,
    args: argparse.Namespace,
    milestones: Sequence[Dict[str, Any]],
) -> None:
    """Year x calendar-month seasonality heatmap."""
    panels: List[Tuple[pd.DataFrame, str]] = []
    if df1 is not None and not df1.empty and "llm_excess_words_per_1k" in df1.columns:
        panels.append((df1, "llm_excess_words_per_1k"))
    elif df1 is not None and not df1.empty and "fre" in df1.columns:
        panels.append((df1, "fre"))
    if df2 is not None and not df2.empty and "ref_invalid_rate" in df2.columns:
        panels.append((df2, "ref_invalid_rate"))

    if not panels:
        return

    fig, axes = plt.subplots(1, len(panels), figsize=(8.2 * len(panels), 7.5))
    axes_list = list(np.atleast_1d(axes))
    fig.suptitle("Year × Calendar-Month Seasonality Heatmap", fontsize=13.5, fontweight="bold", y=1.01)

    month_names = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]

    for ax, (data, metric) in zip(axes_list, panels):
        sub = data[["month_ts", metric]].dropna().copy()
        sub["year"] = sub["month_ts"].dt.year
        sub["month"] = sub["month_ts"].dt.month
        piv = sub.pivot_table(index="year", columns="month", values=metric, aggfunc="mean")
        piv = piv.reindex(columns=range(1, 13)).sort_index()
        if piv.empty:
            continue

        im = ax.imshow(piv.to_numpy(), cmap="viridis", aspect="auto")
        ax.set_xticks(np.arange(12))
        ax.set_xticklabels(month_names, fontsize=8.5)
        ax.set_yticks(np.arange(len(piv.index)))
        ax.set_yticklabels([str(int(y)) for y in piv.index], fontsize=8.5)
        ax.set_xlabel("Calendar Month")
        ax.set_ylabel("Publication Year")
        ax.set_title(METRIC_LABELS.get(metric, metric))
        ax.grid(False)
        fig.colorbar(im, ax=ax, shrink=0.85, pad=0.02)

    _save_fig(
        fig,
        out_dir,
        "04_year_month_seasonality_heatmap",
        args.format,
        milestones=milestones,
        cutoff_ts=cutoff_ts,
        include_key=False,
    )


def plot_05_rolling_cutoff_cohens_d(
    df1: Optional[pd.DataFrame],
    df2: Optional[pd.DataFrame],
    cutoff_ts: pd.Timestamp,
    out_dir: Path,
    args: argparse.Namespace,
    milestones: Sequence[Dict[str, Any]],
) -> None:
    """Sliding candidate-cutoff Cohen's d across time (comparing trailing vs leading windows)."""
    src = df1 if (df1 is not None and not df1.empty) else df2
    if src is None or src.empty:
        return

    metrics = [
        m
        for m in [
            "llm_excess_words_per_1k",
            "mattr_100",
            "sentence_length_std",
            "fre",
            "ref_invalid_rate",
        ]
        if m in src.columns
    ]
    if not metrics:
        return

    months = sorted(src["month_ts"].dropna().unique())
    if len(months) < 12:
        return

    fig, ax = plt.subplots(figsize=(14.0, 6.2))
    clrs = [PALETTE["accent"], PALETTE["primary"], PALETTE["secondary"], PALETTE["tertiary"], PALETTE["quaternary"]]

    for idx, m in enumerate(metrics):
        sub = src[["month_ts", m]].dropna()
        xs: List[pd.Timestamp] = []
        ds: List[float] = []
        for k in range(3, len(months) - 3):
            cand = months[k]
            pre_v = sub.loc[sub["month_ts"] < cand, m].to_numpy(dtype=np.float64)
            post_v = sub.loc[sub["month_ts"] >= cand, m].to_numpy(dtype=np.float64)
            d_val = _cohens_d(pre_v, post_v)
            if not math.isnan(d_val):
                xs.append(cand)
                ds.append(d_val)
        if xs:
            ax.plot(xs, ds, linewidth=2.0, color=clrs[idx % len(clrs)], label=METRIC_LABELS.get(m, m))

    ax.axhline(0.0, color="#444444", linestyle=":", linewidth=1.0)
    _format_date_axis(ax)
    _draw_milestones_and_cutoff(ax, cutoff_ts, milestones=milestones, shade_post=False)
    ax.set_title("Sliding Cutoff Sensitivity: Cohen's d for Every Candidate Split Date")
    ax.set_ylabel("Cohen's d (≥ Cutoff vs. < Cutoff)")
    ax.legend(loc="best", fontsize=8.4)

    _save_fig(
        fig,
        out_dir,
        "05_rolling_cutoff_cohens_d",
        args.format,
        milestones=milestones,
        cutoff_ts=cutoff_ts,
    )


def plot_06_joint_2d_density_shift(
    df1: Optional[pd.DataFrame],
    df2: Optional[pd.DataFrame],
    cutoff_ts: pd.Timestamp,
    out_dir: Path,
    args: argparse.Namespace,
    milestones: Sequence[Dict[str, Any]],
) -> None:
    """2D joint density / contour shift comparing Pre- vs. Post-cutoff papers."""
    if gaussian_kde is None:
        return

    merged = join_p1_p2(df1, df2) if (df1 is not None and not df1.empty and df2 is not None and not df2.empty) else None
    pairs: List[Tuple[pd.DataFrame, str, str, Tuple[float, float], Tuple[float, float], str]] = []

    if df1 is not None and not df1.empty and {"llm_excess_words_per_1k", "sentence_length_std"}.issubset(df1.columns):
        pairs.append((df1, "llm_excess_words_per_1k", "sentence_length_std", (0.0, 6.0), (4.0, 32.0), "Excess Words vs. Burstiness"))

    if merged is not None and not merged.empty and {"llm_excess_words_per_1k", "ref_invalid_rate"}.issubset(merged.columns):
        pairs.append((merged, "llm_excess_words_per_1k", "ref_invalid_rate", (0.0, 6.0), (0.0, 1.0), "Excess Words vs. Ref Invalidity"))

    if not pairs:
        return

    fig, axes = plt.subplots(1, len(pairs), figsize=(7.8 * len(pairs), 6.2))
    axes_list = list(np.atleast_1d(axes))
    fig.suptitle(
        f"2D Joint Density Shift: Pre vs. Post {cutoff_ts.strftime('%Y-%m')}",
        fontsize=13.5,
        fontweight="bold",
        y=1.01,
    )

    for ax, (data, x_col, y_col, (x_lo, x_hi), (y_lo, y_hi), title) in zip(axes_list, pairs):
        sub = data[["month_ts", x_col, y_col]].dropna()
        pre = sub[sub["month_ts"] < cutoff_ts]
        post = sub[sub["month_ts"] >= cutoff_ts]

        xx, yy = np.mgrid[x_lo:x_hi:80j, y_lo:y_hi:80j]
        positions = np.vstack([xx.ravel(), yy.ravel()])

        for era_df, clr, ls, lbl in [
            (pre, PALETTE["pre"], "--", f"Pre {cutoff_ts.strftime('%Y-%m')}"),
            (post, PALETTE["post"], "-", f"Post {cutoff_ts.strftime('%Y-%m')}"),
        ]:
            xv = era_df[x_col].to_numpy(dtype=np.float64)
            yv = era_df[y_col].to_numpy(dtype=np.float64)
            mask = (xv >= x_lo) & (xv <= x_hi) & (yv >= y_lo) & (yv <= y_hi)
            xv, yv = xv[mask], yv[mask]
            if len(xv) < 40:
                continue
            if len(xv) > 6000:
                rng_g = np.random.default_rng(7)
                idx_s = rng_g.choice(len(xv), 6000, replace=False)
                xv, yv = xv[idx_s], yv[idx_s]
            try:
                kde = gaussian_kde(np.vstack([xv, yv]))
                zz = np.reshape(kde(positions), xx.shape)
                ax.contour(xx, yy, zz, levels=5, colors=clr, linestyles=ls, linewidths=1.6)
                ax.plot([], [], color=clr, linestyle=ls, linewidth=1.8, label=lbl)
            except Exception:
                continue

        ax.set_xlim(x_lo, x_hi)
        ax.set_ylim(y_lo, y_hi)
        ax.set_xlabel(METRIC_LABELS.get(x_col, x_col))
        ax.set_ylabel(METRIC_LABELS.get(y_col, y_col))
        ax.set_title(title)
        ax.legend(loc="best")

    _save_fig(
        fig,
        out_dir,
        "06_joint_2d_density_shift",
        args.format,
        milestones=milestones,
        cutoff_ts=cutoff_ts,
        include_key=False,
    )


def plot_07_coding_agent_structural_footprint(
    df1: Optional[pd.DataFrame],
    cutoff_ts: pd.Timestamp,
    out_dir: Path,
    args: argparse.Namespace,
    milestones: Sequence[Dict[str, Any]],
) -> None:
    """Structural and code/appendix/limitations/figure/table trends split by CS vs non-CS."""
    if df1 is None or df1.empty or "arxiv_primary_group" not in df1.columns:
        return

    candidates = [
        ("has_code_url", "Code URL Share", True),
        ("has_appendix", "Appendix Share", True),
        ("has_limitations_or_ethics", "Limitations/Ethics Share", True),
        ("figure_mention_count", "Figure Mentions / Paper", False),
        ("table_mention_count", "Table Mentions / Paper", False),
    ]
    avail = [(m, t, p) for m, t, p in candidates if m in df1.columns]
    if not avail:
        return

    sub = df1.copy()
    sub["is_cs"] = np.where(sub["arxiv_primary_group"].str.lower() == "cs", "cs", "non-cs")

    ncols = 3
    nrows = math.ceil(len(avail) / ncols)
    fig, axes = plt.subplots(nrows, ncols, figsize=(16.5, 4.9 * nrows))
    axes_flat = np.atleast_1d(axes).flat
    fig.suptitle(
        "Structural & Coding/Agentic Footprint: Computer Science vs. Non-CS",
        fontsize=13.5,
        fontweight="bold",
        y=1.01,
    )

    for idx, (metric, title, as_pct) in enumerate(avail):
        ax = axes_flat[idx]
        scale = 100.0 if as_pct else 1.0
        for grp_lbl, clr in [("cs", PALETTE["primary"]), ("non-cs", PALETTE["secondary"])]:
            g_df = sub[sub["is_cs"] == grp_lbl][["month_ts", metric]].dropna()
            if g_df.empty:
                continue
            bins = _bin_series(g_df, args.freq)
            grp = g_df.groupby(bins)[metric]
            agg = pd.DataFrame({"count": grp.count(), "mean": grp.mean()})
            agg = agg[agg["count"] >= max(3, args.min_per_bin // 2)].sort_index()
            if agg.empty:
                continue
            y = (agg["mean"] * scale).rolling(args.rolling, center=True, min_periods=1).mean()
            ax.plot(agg.index, y, color=clr, linewidth=2.0, label=f"{grp_lbl} (n={len(g_df):,})")

        _format_date_axis(ax)
        _draw_milestones_and_cutoff(ax, cutoff_ts, milestones=milestones)
        if as_pct:
            ax.yaxis.set_major_formatter(mticker.FormatStrFormatter("%.1f%%"))
        ax.set_title(title)
        ax.set_ylabel("%" if as_pct else title)
        ax.legend(loc="best", fontsize=8.3)

    for idx in range(len(avail), len(axes_flat)):
        axes_flat[idx].set_visible(False)

    _save_fig(
        fig,
        out_dir,
        "07_coding_agent_structural_footprint",
        args.format,
        milestones=milestones,
        cutoff_ts=cutoff_ts,
    )


def plot_08_ecdf_distribution_comparison(
    df1: Optional[pd.DataFrame],
    df2: Optional[pd.DataFrame],
    cutoff_ts: pd.Timestamp,
    out_dir: Path,
    args: argparse.Namespace,
    milestones: Sequence[Dict[str, Any]],
) -> None:
    """Pre- vs. Post-cutoff Empirical Cumulative Distribution Functions (ECDFs)."""
    specs: List[Tuple[pd.DataFrame, str, bool]] = []
    if df1 is not None and not df1.empty:
        for m, pct in [
            ("llm_excess_words_per_1k", False),
            ("mattr_100", False),
            ("sentence_length_std", False),
        ]:
            if m in df1.columns:
                specs.append((df1, m, pct))
    if df2 is not None and not df2.empty:
        for m, pct in [("ref_invalid_rate", True), ("mean_match_score", False)]:
            if m in df2.columns:
                specs.append((df2, m, pct))

    if not specs:
        return

    ncols = 3
    nrows = math.ceil(len(specs) / ncols)
    fig, axes = plt.subplots(nrows, ncols, figsize=(16.5, 4.9 * nrows))
    axes_flat = np.atleast_1d(axes).flat
    fig.suptitle(
        f"Empirical CDFs: Pre vs. Post {cutoff_ts.strftime('%Y-%m')}",
        fontsize=13.5,
        fontweight="bold",
        y=1.01,
    )

    for idx, (data, metric, as_pct) in enumerate(specs):
        ax = axes_flat[idx]
        scale = 100.0 if as_pct else 1.0
        sub = data[["month_ts", metric]].dropna()
        for era_lbl, mask, clr, ls in [
            (f"Pre {cutoff_ts.strftime('%Y-%m')}", sub["month_ts"] < cutoff_ts, PALETTE["pre"], "--"),
            (f"Post {cutoff_ts.strftime('%Y-%m')}", sub["month_ts"] >= cutoff_ts, PALETTE["post"], "-"),
        ]:
            vals = sub.loc[mask, metric].to_numpy(dtype=np.float64) * scale
            if len(vals) < 10:
                continue
            if len(vals) > 25000:
                rng_e = np.random.default_rng(2026)
                vals = rng_e.choice(vals, 25000, replace=False)
            xs = np.sort(vals)
            ys = np.arange(1, len(xs) + 1) / len(xs)
            ax.plot(xs, ys, color=clr, linestyle=ls, linewidth=2.0, label=era_lbl)

        ax.set_xlabel(METRIC_LABELS.get(metric, metric))
        ax.set_ylabel("Cumulative Share")
        ax.set_title(METRIC_LABELS.get(metric, metric))
        if as_pct:
            ax.xaxis.set_major_formatter(mticker.FormatStrFormatter("%.0f%%"))
        ax.legend(loc="best", fontsize=8.3)

    for idx in range(len(specs), len(axes_flat)):
        axes_flat[idx].set_visible(False)

    _save_fig(
        fig,
        out_dir,
        "08_ecdf_distribution_comparison",
        args.format,
        milestones=milestones,
        cutoff_ts=cutoff_ts,
        include_key=False,
    )


# ---------------------------------------------------------------------------
# CLI & Entrypoint
# ---------------------------------------------------------------------------


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Standalone heatmap, correlation-shift, rolling-cutoff, CS-footprint & ECDF plotting script.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--metrics-csv", type=str, default=None, help="Path to Pass 1 CSV.")
    parser.add_argument("--refs-csv", type=str, default=None, help="Path to Pass 2 CSV.")
    parser.add_argument("--output-dir", type=str, default="heatmap_plots", help="Output directory.")
    parser.add_argument("--format", choices=["png", "pdf", "svg"], default="png", help="Figure format.")
    parser.add_argument("--dpi", type=int, default=180, help="Resolution in DPI.")
    parser.add_argument("--cutoff-date", type=str, default="2022-11", help="Cutoff date (YYYY-MM).")
    parser.add_argument("--start-date", type=str, default=None, help="Earliest date (YYYY-MM).")
    parser.add_argument("--end-date", type=str, default=None, help="Latest date (YYYY-MM).")
    parser.add_argument("--freq", choices=["M", "MS", "Q", "QS"], default="MS", help="Bin frequency.")
    parser.add_argument("--rolling", type=int, default=3, help="Rolling window in bins.")
    parser.add_argument("--min-per-bin", type=int, default=10, help="Min papers per bin.")
    parser.add_argument("--groups", type=str, default=None, help="Comma-separated discipline groups.")
    parser.add_argument("--min-words", type=int, default=300, help="Min body word count (Pass 1).")
    parser.add_argument("--min-alpha-ratio", type=float, default=0.0, help="Min alpha char ratio (Pass 1).")
    parser.add_argument("--min-refs-checked", type=int, default=1, help="Min checked refs (Pass 2).")
    parser.add_argument("--no-dedup", action="store_true", help="Disable deduplication.")

    parser.add_argument("--no-milestones", action="store_true", help="Disable milestone lines.")
    parser.add_argument("--grammarly-release", type=str, default="2009-07", help="Grammarly release (YYYY-MM).")
    parser.add_argument("--grammarly-adoption", type=str, default="2016-01", help="Grammarly adoption (YYYY-MM).")
    parser.add_argument("--writelatex-date", type=str, default="2014-01", help="WriteLaTeX release (YYYY-MM).")
    parser.add_argument("--overleaf-date", type=str, default="2018-09", help="Overleaf launch (YYYY-MM).")
    parser.add_argument("--claude-code-date", type=str, default="2025-02", help="Claude Code 1st release (YYYY-MM).")

    args = parser.parse_args(argv)
    if not args.metrics_csv and not args.refs_csv:
        parser.error("Provide at least one of --metrics-csv or --refs-csv.")
    if args.freq == "M":
        args.freq = "MS"
    elif args.freq == "Q":
        args.freq = "QS"
    return args


def main(argv: Optional[Sequence[str]] = None) -> None:
    args = parse_args(argv)
    configure_matplotlib(dpi=args.dpi)

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    cutoff_ts = pd.to_datetime(args.cutoff_date[:7], format="%Y-%m")
    milestones = build_milestones(args)
    groups_set = {g.strip().lower() for g in args.groups.split(",") if g.strip()} if args.groups else None
    dedup = not args.no_dedup

    df1 = (
        load_pass1(
            args.metrics_csv,
            min_words=args.min_words,
            min_alpha_ratio=args.min_alpha_ratio,
            start_date=args.start_date,
            end_date=args.end_date,
            groups=groups_set,
            deduplicate=dedup,
        )
        if args.metrics_csv
        else None
    )
    df2 = (
        load_pass2(
            args.refs_csv,
            min_refs_checked=args.min_refs_checked,
            start_date=args.start_date,
            end_date=args.end_date,
            groups=groups_set,
            deduplicate=dedup,
        )
        if args.refs_csv
        else None
    )

    print(f"Generating heatmap & diagnostic figures in {out_dir.resolve()} ...")
    plot_01_feature_by_year_heatmap(df1, df2, cutoff_ts, out_dir, args, milestones)
    plot_02_correlation_and_delta_r_heatmaps(df1, df2, cutoff_ts, out_dir, args, milestones)
    plot_03_discipline_by_metric_effect_heatmap(df1, df2, cutoff_ts, out_dir, args, milestones)
    plot_04_year_month_seasonality_heatmap(df1, df2, cutoff_ts, out_dir, args, milestones)
    plot_05_rolling_cutoff_cohens_d(df1, df2, cutoff_ts, out_dir, args, milestones)
    plot_06_joint_2d_density_shift(df1, df2, cutoff_ts, out_dir, args, milestones)
    plot_07_coding_agent_structural_footprint(df1, cutoff_ts, out_dir, args, milestones)
    plot_08_ecdf_distribution_comparison(df1, df2, cutoff_ts, out_dir, args, milestones)
    print(f"Done. Figures saved to: {out_dir.resolve()}")


if __name__ == "__main__":
    main()
