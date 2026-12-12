#!/usr/bin/env python3
"""
Pass 3B (Deep Dive): Distributional, Tail, Counterfactual & Forensics Plots
=========================================================================

Standalone companion plotting script for Pass 1 (arxiv_metrics.csv) and
Pass 2 (ref_validation.csv) outputs.

Designed for large longitudinal corpora (200,000+ papers on 8 GB RAM):
loads compact numeric dtypes, filters early, and aggregates per bin/year.

Dependencies:
    pip install pandas numpy matplotlib scipy

Usage:
    python plot_deep_dive.py \\
        --metrics-csv arxiv_metrics.csv \\
        --refs-csv ref_validation.csv \\
        --cutoff-date 2022-11 \\
        --output-dir deep_dive_plots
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
# Styling, Milestones & Metric Labels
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

DISCIPLINE_COLORS = [
    "#1f77b4",
    "#d95f02",
    "#1b9e77",
    "#7570b3",
    "#e7298a",
    "#66a61e",
    "#e6ab02",
    "#a6761d",
]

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
    "fre": "Flesch Reading Ease (FRE)",
    "fkgl": "Flesch-Kincaid Grade Level (FKGL)",
    "cli": "Coleman-Liau Index (CLI)",
    "fog": "Gunning Fog Index",
    "mattr_100": "Lexical Diversity (MATTR-100)",
    "yules_k": "Yule's K (Lower = Richer Vocab)",
    "hapax_ratio": "Hapax Legomena Ratio",
    "shannon_char_entropy": "Shannon Character Entropy (bits)",
    "shannon_word_entropy": "Shannon Word Entropy (bits)",
    "avg_sentence_length": "Avg Sentence Length (words)",
    "sentence_length_std": "Sentence Length Std Dev (Burstiness)",
    "sentence_length_iqr": "Sentence Length IQR (words)",
    "passive_voice_ratio": "Passive Voice Ratio",
    "hedging_per_1k": "Hedging Words / 1k words",
    "booster_per_1k": "Booster Words / 1k words",
    "dash_per_1k": "Em/En Dashes / 1k words",
    "semicolon_per_1k": "Semicolons / 1k words",
    "llm_excess_words_per_1k": "LLM Excess Words / 1k words",
    "control_words_per_1k": "Neutral Control Words / 1k words",
    "abstract_fre": "Abstract FRE",
    "abstract_fkgl": "Abstract FKGL",
    "abstract_mattr_100": "Abstract MATTR-100",
    "abstract_passive_ratio": "Abstract Passive Voice Ratio",
    "author_count": "Estimated Author Count",
    "page_count": "Page Count",
    "word_count": "Body Word Count",
    "has_code_url": "Papers with Code URL (Share)",
    "has_appendix": "Papers with Appendix (Share)",
    "has_limitations_or_ethics": "Papers with Limitations/Ethics (Share)",
    "ref_count": "Reference Count / Paper",
    "ref_mean_age": "Mean Citation Age (years)",
    "ref_future_year_flags": "Future-Year Ref Flags / Paper",
    "ref_malformed_doi_flags": "Malformed DOI Flags / Paper",
    "ref_validity_rate": "Overall Reference Validity Rate",
    "ref_invalid_rate": "Overall Reference Invalid/Unverified Rate",
    "doi_valid_rate": "DOI Validity Rate",
    "arxiv_valid_rate": "arXiv Citation Validity Rate",
    "entry_verified_rate": "Free-Text Entry Verification Rate",
    "has_any_invalid_ref": "Papers with >=1 Invalid/Unverified Ref",
    "mean_match_score": "Mean Bibliographic Match Score",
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
    "has_limitations_or_ethics",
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
            "font.size": 10,
            "axes.titlesize": 11.5,
            "axes.titleweight": "bold",
            "axes.labelsize": 10,
            "legend.fontsize": 8.6,
            "legend.frameon": True,
            "legend.facecolor": "white",
            "legend.edgecolor": "#dddddd",
            "xtick.labelsize": 8.8,
            "ytick.labelsize": 8.8,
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
    y_anchor: float = -0.06,
) -> None:
    handles = milestone_legend_handles(milestones=milestones, cutoff_ts=cutoff_ts)
    if not handles:
        return
    fig.legend(
        handles=handles,
        loc="upper center",
        bbox_to_anchor=(0.5, y_anchor),
        ncol=min(len(handles), 3),
        fontsize=11,
        frameon=True,
        facecolor="white",
        edgecolor="#cccccc",
        title="Vertical Line Key (Milestones & Cutoff)",
        title_fontsize=13.0,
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
    bottom_pad: float = 0.06,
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


# ---------------------------------------------------------------------------
# Deep-Dive Figures
# ---------------------------------------------------------------------------


def plot_01_quantile_trajectories(
    df1: Optional[pd.DataFrame],
    df2: Optional[pd.DataFrame],
    cutoff_ts: pd.Timestamp,
    out_dir: Path,
    args: argparse.Namespace,
    milestones: Sequence[Dict[str, Any]],
) -> None:
    specs: List[Tuple[pd.DataFrame, str, bool]] = []
    if df1 is not None and not df1.empty:
        for m, pct in [
            ("llm_excess_words_per_1k", False),
            ("mattr_100", False),
            ("sentence_length_std", False),
        ]:
            if m in df1.columns:
                specs.append((df1, m, pct))
    if df2 is not None and not df2.empty and "ref_invalid_rate" in df2.columns:
        specs.append((df2, "ref_invalid_rate", True))

    if not specs:
        return

    n = len(specs)
    ncols = 2
    nrows = math.ceil(n / ncols)
    fig, axes = plt.subplots(nrows, ncols, figsize=(15.5, 5.2 * nrows))
    axes_flat = np.atleast_1d(axes).flat
    fig.suptitle(
        "Distributional Tail Check: Quantile Trajectories (p10, p25, p50, p75, p90, p99)",
        fontsize=13.5,
        fontweight="bold",
        y=1.01,
    )

    q_styles = [
        (0.99, ":", 1.3, "#8e0152", "p99"),
        (0.90, "--", 1.6, "#c51b7d", "p90"),
        (0.75, "-", 1.4, "#de77ae", "p75"),
        (0.50, "-", 2.3, "#1f5a99", "p50 (median)"),
        (0.25, "-", 1.4, "#4d9221", "p25"),
        (0.10, "--", 1.5, "#276419", "p10"),
    ]

    for ax, (data, metric, as_pct) in zip(axes_flat, specs):
        scale = 100.0 if as_pct else 1.0
        sub = data[["month_ts", metric]].dropna()
        bins = _bin_series(sub, args.freq)
        counts = sub.groupby(bins)[metric].count()
        valid_bins = counts[counts >= args.min_per_bin].index
        sub = sub[bins.isin(valid_bins)]
        bins = bins[bins.isin(valid_bins)]

        if sub.empty:
            ax.text(0.5, 0.5, "Insufficient data", ha="center", va="center", transform=ax.transAxes)
            continue

        for q, ls, lw, clr, lbl in q_styles:
            q_ser = (
                sub.groupby(bins)[metric]
                .quantile(q)
                .sort_index()
                * scale
            )
            if args.rolling > 1 and len(q_ser) >= args.rolling:
                q_ser = q_ser.rolling(args.rolling, center=True, min_periods=1).mean()
            ax.plot(q_ser.index, q_ser.values, linestyle=ls, linewidth=lw, color=clr, label=lbl)

        _format_date_axis(ax)
        _draw_milestones_and_cutoff(ax, cutoff_ts, milestones=milestones)
        ax.set_title(METRIC_LABELS.get(metric, metric))
        ax.set_ylabel("%" if as_pct else METRIC_LABELS.get(metric, metric))
        if as_pct:
            ax.yaxis.set_major_formatter(mticker.FormatStrFormatter("%.1f%%"))
        ax.legend(loc="upper left", ncol=3, fontsize=7.8)

    for idx in range(len(specs), len(axes_flat)):
        axes_flat[idx].set_visible(False)

    _save_fig(
        fig,
        out_dir,
        "01_quantile_trajectories",
        args.format,
        milestones=milestones,
        cutoff_ts=cutoff_ts,
    )


def plot_02_annual_ridgeline_distributions(
    df1: Optional[pd.DataFrame],
    cutoff_ts: pd.Timestamp,
    out_dir: Path,
    args: argparse.Namespace,
    milestones: Sequence[Dict[str, Any]],
) -> None:
    if df1 is None or df1.empty or gaussian_kde is None:
        return
    candidates = [
        ("llm_excess_words_per_1k", (0.0, 8.0)),
        ("mattr_100", (0.35, 0.95)),
        ("sentence_length_std", (2.0, 35.0)),
    ]
    avail = [(m, rng) for m, rng in candidates if m in df1.columns]
    if not avail:
        return

    fig, axes = plt.subplots(1, len(avail), figsize=(6.2 * len(avail), 9.5))
    axes_list = list(np.atleast_1d(axes))
    fig.suptitle(
        "Annual Density Ridges (Tail & Bimodality Check by Publication Year)",
        fontsize=13.5,
        fontweight="bold",
        y=1.01,
    )

    tmp = df1.copy()
    tmp["year"] = tmp["month_ts"].dt.year
    years = sorted(y for y in tmp["year"].dropna().unique() if y >= 2005)
    if len(years) > 22:
        years = years[-22:]

    cutoff_year = cutoff_ts.year
    grid_pts = 200
    step = 0.72

    for ax, (metric, (lo, hi)) in zip(axes_list, avail):
        x_grid = np.linspace(lo, hi, grid_pts)
        for idx, yr in enumerate(years):
            vals = tmp.loc[tmp["year"] == yr, metric].dropna().to_numpy(dtype=np.float64)
            vals = vals[(vals >= lo) & (vals <= hi)]
            if len(vals) < 30:
                continue
            if len(vals) > 8000:
                rng_gen = np.random.default_rng(100 + yr)
                vals = rng_gen.choice(vals, 8000, replace=False)
            try:
                kde = gaussian_kde(vals)
                dens = kde(x_grid)
                if dens.max() > 0:
                    dens = dens / dens.max() * step * 0.92
            except Exception:
                continue

            baseline = idx * step
            clr = PALETTE["post"] if yr >= cutoff_year else PALETTE["pre"]
            ax.fill_between(x_grid, baseline, baseline + dens, color=clr, alpha=0.55, linewidth=0)
            ax.plot(x_grid, baseline + dens, color="#222222", linewidth=0.8)

        ax.set_yticks([i * step for i, yr in enumerate(years) if len(tmp[tmp["year"] == yr]) >= 30])
        ax.set_yticklabels([str(yr) for yr in years if len(tmp[tmp["year"] == yr]) >= 30], fontsize=8.5)
        ax.set_xlim(lo, hi)
        ax.set_xlabel(METRIC_LABELS.get(metric, metric))
        ax.set_ylabel("Publication Year")
        ax.set_title(f"{METRIC_LABELS.get(metric, metric)} (Blue < {cutoff_year}, Red >= {cutoff_year})")

    _save_fig(
        fig,
        out_dir,
        "02_annual_ridgeline_distributions",
        args.format,
        milestones=milestones,
        cutoff_ts=cutoff_ts,
        include_key=True,
    )


def plot_03_did_event_study_lexicon(
    df1: Optional[pd.DataFrame],
    cutoff_ts: pd.Timestamp,
    out_dir: Path,
    args: argparse.Namespace,
    milestones: Sequence[Dict[str, Any]],
) -> None:
    if df1 is None or df1.empty:
        return
    if not {"llm_excess_words_per_1k", "control_words_per_1k"}.issubset(df1.columns):
        return

    sub = df1[["month_ts", "llm_excess_words_per_1k", "control_words_per_1k"]].dropna().copy()
    sub["spread"] = sub["llm_excess_words_per_1k"] - sub["control_words_per_1k"]
    bins = _bin_series(sub, args.freq)
    grp = sub.groupby(bins)["spread"]
    agg = pd.DataFrame({"count": grp.count(), "mean": grp.mean(), "std": grp.std()})
    agg = agg[agg["count"] >= args.min_per_bin].sort_index()
    if agg.empty:
        return

    agg["ci95"] = 1.96 * (agg["std"] / np.sqrt(agg["count"].clip(lower=1))).fillna(0.0)
    pre_baseline = agg.loc[agg.index < cutoff_ts, "mean"].mean()
    if pd.isna(pre_baseline):
        pre_baseline = 0.0

    rel_mean = agg["mean"] - pre_baseline
    if args.rolling > 1 and len(rel_mean) >= args.rolling:
        rel_smooth = rel_mean.rolling(args.rolling, center=True, min_periods=1).mean()
    else:
        rel_smooth = rel_mean

    fig, ax = plt.subplots(figsize=(13.5, 6.2))
    ax.fill_between(
        agg.index,
        rel_mean - agg["ci95"],
        rel_mean + agg["ci95"],
        color=PALETTE["accent"],
        alpha=0.16,
        linewidth=0,
        label="95% CI",
    )
    ax.plot(
        agg.index,
        rel_mean,
        color=PALETTE["accent"],
        alpha=0.45,
        linewidth=1.1,
        marker="o",
        markersize=2.5,
        label="Monthly spread diff",
    )
    ax.plot(
        agg.index,
        rel_smooth,
        color=PALETTE["accent"],
        linewidth=2.3,
        label=f"{args.rolling}-bin smoothed diff",
    )
    ax.axhline(0.0, color="#444444", linestyle=":", linewidth=1.1, label="Pre-cutoff baseline = 0")
    _format_date_axis(ax)
    _draw_milestones_and_cutoff(ax, cutoff_ts, milestones=milestones)
    ax.set_title("Excess-Word vs. Control-Word Spread Relative to Pre-Cutoff Baseline")
    ax.set_ylabel("Δ(LLM Excess − Control) per 1k words")
    ax.legend(loc="upper left")

    _save_fig(
        fig,
        out_dir,
        "03_did_event_study_lexicon",
        args.format,
        milestones=milestones,
        cutoff_ts=cutoff_ts,
    )


def plot_04_body_vs_abstract_divergence(
    df1: Optional[pd.DataFrame],
    cutoff_ts: pd.Timestamp,
    out_dir: Path,
    args: argparse.Namespace,
    milestones: Sequence[Dict[str, Any]],
) -> None:
    if df1 is None or df1.empty:
        return
    pairs = [
        ("fre", "abstract_fre", "Abstract − Body FRE", False),
        ("fkgl", "abstract_fkgl", "Abstract − Body FKGL", False),
        ("mattr_100", "abstract_mattr_100", "Abstract − Body MATTR-100", False),
        ("passive_voice_ratio", "abstract_passive_ratio", "Abstract − Body Passive Ratio", True),
    ]
    valid = [(b, a, t, p) for b, a, t, p in pairs if {b, a}.issubset(df1.columns)]
    if not valid:
        return

    fig, axes = plt.subplots(2, 2, figsize=(14.5, 9.6))
    fig.suptitle(
        "Within-Paper Divergence: Abstract vs. Full Body Over Time",
        fontsize=13.5,
        fontweight="bold",
        y=1.01,
    )

    for ax, (b_col, a_col, title, as_pct) in zip(axes.flat, valid):
        scale = 100.0 if as_pct else 1.0
        sub = df1[["month_ts", b_col, a_col]].dropna().copy()
        sub["diff"] = (sub[a_col] - sub[b_col]) * scale
        bins = _bin_series(sub, args.freq)
        grp = sub.groupby(bins)["diff"]
        agg = pd.DataFrame({"count": grp.count(), "mean": grp.mean(), "std": grp.std()})
        agg = agg[agg["count"] >= args.min_per_bin].sort_index()
        if agg.empty:
            ax.text(0.5, 0.5, "Insufficient data", ha="center", va="center", transform=ax.transAxes)
            continue
        agg["ci95"] = 1.96 * (agg["std"] / np.sqrt(agg["count"].clip(lower=1))).fillna(0.0)
        smooth = agg["mean"].rolling(args.rolling, center=True, min_periods=1).mean()

        ax.fill_between(
            agg.index,
            agg["mean"] - agg["ci95"],
            agg["mean"] + agg["ci95"],
            color=PALETTE["quaternary"],
            alpha=0.16,
            linewidth=0,
        )
        ax.plot(agg.index, smooth, color=PALETTE["quaternary"], linewidth=2.1, label="Smoothed Δ (Abs − Body)")
        ax.axhline(0.0, color="#555555", linestyle=":", linewidth=1.0)
        _format_date_axis(ax)
        _draw_milestones_and_cutoff(ax, cutoff_ts, milestones=milestones)
        ax.set_title(title)
        ax.set_ylabel("% points" if as_pct else "Difference (Abstract − Body)")
        if as_pct:
            ax.yaxis.set_major_formatter(mticker.FormatStrFormatter("%.1f%%"))
        ax.legend(loc="best")

    _save_fig(
        fig,
        out_dir,
        "04_body_vs_abstract_divergence",
        args.format,
        milestones=milestones,
        cutoff_ts=cutoff_ts,
    )


def plot_05_ref_failure_mode_breakdown(
    df1: Optional[pd.DataFrame],
    df2: Optional[pd.DataFrame],
    cutoff_ts: pd.Timestamp,
    out_dir: Path,
    args: argparse.Namespace,
    milestones: Sequence[Dict[str, Any]],
) -> None:
    panels: List[Tuple[pd.DataFrame, str, str, bool]] = []
    if df2 is not None and not df2.empty:
        for col, lbl, pct in [
            ("dois_invalid", "Invalid DOIs / Paper", False),
            ("arxiv_refs_invalid", "Invalid arXiv Refs / Paper", False),
            ("entries_unverified", "Unverified Free-Text Refs / Paper", False),
            ("mean_match_score", "Mean Bibliographic Match Score", False),
        ]:
            if col in df2.columns:
                panels.append((df2, col, lbl, pct))
    if df1 is not None and not df1.empty:
        for col, lbl, pct in [
            ("ref_future_year_flags", "Future-Year Ref Flags / Paper", False),
            ("ref_malformed_doi_flags", "Malformed DOI Flags / Paper", False),
        ]:
            if col in df1.columns:
                panels.append((df1, col, lbl, pct))

    if not panels:
        return

    ncols = 3
    nrows = math.ceil(len(panels) / ncols)
    fig, axes = plt.subplots(nrows, ncols, figsize=(16.5, 4.9 * nrows))
    axes_flat = np.atleast_1d(axes).flat
    fig.suptitle(
        "Reference Integrity Forensics: Failure Modes & Match Quality Over Time",
        fontsize=13.5,
        fontweight="bold",
        y=1.01,
    )

    colors = [
        PALETTE["cutoff"],
        PALETTE["secondary"],
        PALETTE["accent"],
        PALETTE["primary"],
        PALETTE["quaternary"],
        PALETTE["tertiary"],
    ]

    for idx, (data, col, title, as_pct) in enumerate(panels):
        ax = axes_flat[idx]
        sub = data[["month_ts", col]].dropna()
        bins = _bin_series(sub, args.freq)
        grp = sub.groupby(bins)[col]
        agg = pd.DataFrame({"count": grp.count(), "mean": grp.mean(), "std": grp.std()})
        agg = agg[agg["count"] >= max(3, args.min_per_bin // 2)].sort_index()
        if agg.empty:
            ax.text(0.5, 0.5, "Insufficient data", ha="center", va="center", transform=ax.transAxes)
            continue
        scale = 100.0 if as_pct else 1.0
        y = agg["mean"] * scale
        ci = 1.96 * (agg["std"] * scale / np.sqrt(agg["count"].clip(lower=1))).fillna(0.0)
        smooth = y.rolling(args.rolling, center=True, min_periods=1).mean()
        clr = colors[idx % len(colors)]

        ax.fill_between(agg.index, y - ci, y + ci, color=clr, alpha=0.15, linewidth=0)
        ax.plot(agg.index, smooth, color=clr, linewidth=2.1)
        _format_date_axis(ax)
        _draw_milestones_and_cutoff(ax, cutoff_ts, milestones=milestones)
        ax.set_title(title)
        ax.set_ylabel("%" if as_pct else title)
        if as_pct:
            ax.yaxis.set_major_formatter(mticker.FormatStrFormatter("%.1f%%"))

    for idx in range(len(panels), len(axes_flat)):
        axes_flat[idx].set_visible(False)

    _save_fig(
        fig,
        out_dir,
        "05_ref_failure_mode_breakdown",
        args.format,
        milestones=milestones,
        cutoff_ts=cutoff_ts,
    )


def plot_06_field_mix_counterfactual(
    df1: Optional[pd.DataFrame],
    cutoff_ts: pd.Timestamp,
    out_dir: Path,
    args: argparse.Namespace,
    milestones: Sequence[Dict[str, Any]],
) -> None:
    if df1 is None or df1.empty or "arxiv_primary_group" not in df1.columns:
        return
    valid_grp = df1[df1["arxiv_primary_group"] != "unknown"].copy()
    if valid_grp.empty or valid_grp["arxiv_primary_group"].nunique() < 2:
        return

    ref_year = 2019 if 2019 in valid_grp["month_ts"].dt.year.values else int(valid_grp["month_ts"].dt.year.median())
    ref_weights = (
        valid_grp[valid_grp["month_ts"].dt.year == ref_year]["arxiv_primary_group"]
        .value_counts(normalize=True)
    )
    if ref_weights.empty:
        return

    metrics = [
        ("fre", "Flesch Reading Ease (FRE)", False),
        ("mattr_100", "Lexical Diversity (MATTR-100)", False),
        ("llm_excess_words_per_1k", "LLM Excess Words / 1k words", False),
        ("passive_voice_ratio", "Passive Voice Ratio", True),
    ]
    avail = [(m, t, p) for m, t, p in metrics if m in valid_grp.columns]
    if not avail:
        return

    fig, axes = plt.subplots(2, 2, figsize=(15, 9.6))
    fig.suptitle(
        f"Field-Mix Counterfactual: Observed vs. {ref_year} Discipline-Weighted Trend",
        fontsize=13.5,
        fontweight="bold",
        y=1.01,
    )

    for ax, (metric, title, as_pct) in zip(axes.flat, avail):
        scale = 100.0 if as_pct else 1.0
        sub = valid_grp[["month_ts", "arxiv_primary_group", metric]].dropna()
        bins = _bin_series(sub, args.freq)
        sub = sub.assign(_bin=bins)

        # Observed mean per bin
        b_counts = sub.groupby("_bin")[metric].count()
        keep_bins = b_counts[b_counts >= args.min_per_bin].index
        sub_k = sub[sub["_bin"].isin(keep_bins)]
        obs = sub_k.groupby("_bin")[metric].mean().sort_index() * scale

        # Reweighted counterfactual per bin
        cell_means = sub_k.groupby(["_bin", "arxiv_primary_group"])[metric].mean().unstack("arxiv_primary_group")
        common_cols = [c for c in ref_weights.index if c in cell_means.columns]
        if not common_cols or cell_means.empty:
            ax.text(0.5, 0.5, "Insufficient group overlap", ha="center", va="center", transform=ax.transAxes)
            continue

        w = ref_weights[common_cols]
        w = w / w.sum()
        cf_vals: List[Tuple[pd.Timestamp, float]] = []
        for idx_ts, row in cell_means[common_cols].iterrows():
            present = row.dropna()
            if present.empty:
                continue
            pw = w[present.index]
            pw = pw / pw.sum()
            cf_vals.append((idx_ts, float((present * pw).sum()) * scale))

        if not obs.empty and cf_vals:
            cf_s = pd.Series(dict(cf_vals)).sort_index()
            obs_sm = obs.rolling(args.rolling, center=True, min_periods=1).mean()
            cf_sm = cf_s.rolling(args.rolling, center=True, min_periods=1).mean()
            ax.plot(obs.index, obs_sm, color=PALETTE["primary"], linewidth=2.2, label="Observed")
            ax.plot(cf_s.index, cf_sm, color=PALETTE["secondary"], linewidth=2.1, linestyle="--", label=f"Fixed {ref_year} Mix")
            _format_date_axis(ax)
            _draw_milestones_and_cutoff(ax, cutoff_ts, milestones=milestones)
            if as_pct:
                ax.yaxis.set_major_formatter(mticker.FormatStrFormatter("%.1f%%"))
            ax.legend(loc="best")
        ax.set_title(title)
        ax.set_ylabel("%" if as_pct else title)

    _save_fig(
        fig,
        out_dir,
        "06_field_mix_counterfactual",
        args.format,
        milestones=milestones,
        cutoff_ts=cutoff_ts,
    )


def plot_07_team_size_and_structure(
    df1: Optional[pd.DataFrame],
    cutoff_ts: pd.Timestamp,
    out_dir: Path,
    args: argparse.Namespace,
    milestones: Sequence[Dict[str, Any]],
) -> None:
    if df1 is None or df1.empty or "author_count" not in df1.columns:
        return
    sub = df1.dropna(subset=["author_count"]).copy()
    sub["team_tier"] = np.where(
        sub["author_count"] <= 1.0,
        "Solo (1)",
        np.where(sub["author_count"] <= 4.0, "Small Team (2-4)", "Large Team (5+)"),
    )

    metrics = [
        ("llm_excess_words_per_1k", "LLM Excess Words / 1k words", False),
        ("has_code_url", "Papers with Code URL", True),
        ("has_limitations_or_ethics", "Papers with Limitations/Ethics", True),
        ("mattr_100", "Lexical Diversity (MATTR-100)", False),
    ]
    avail = [(m, t, p) for m, t, p in metrics if m in sub.columns]
    if not avail:
        return

    fig, axes = plt.subplots(2, 2, figsize=(15, 9.6))
    fig.suptitle(
        "Authorship Team Size Stratification Over Time",
        fontsize=13.5,
        fontweight="bold",
        y=1.01,
    )

    tiers = [
        ("Solo (1)", PALETTE["primary"]),
        ("Small Team (2-4)", PALETTE["tertiary"]),
        ("Large Team (5+)", PALETTE["secondary"]),
    ]

    for ax, (metric, title, as_pct) in zip(axes.flat, avail):
        scale = 100.0 if as_pct else 1.0
        for tier_lbl, clr in tiers:
            t_df = sub[sub["team_tier"] == tier_lbl][["month_ts", metric]].dropna()
            if t_df.empty:
                continue
            bins = _bin_series(t_df, args.freq)
            grp = t_df.groupby(bins)[metric]
            agg = pd.DataFrame({"count": grp.count(), "mean": grp.mean()})
            agg = agg[agg["count"] >= max(3, args.min_per_bin // 2)].sort_index()
            if agg.empty:
                continue
            y = (agg["mean"] * scale).rolling(args.rolling, center=True, min_periods=1).mean()
            ax.plot(agg.index, y, color=clr, linewidth=2.0, label=f"{tier_lbl} (n={len(t_df):,})")

        _format_date_axis(ax)
        _draw_milestones_and_cutoff(ax, cutoff_ts, milestones=milestones)
        if as_pct:
            ax.yaxis.set_major_formatter(mticker.FormatStrFormatter("%.1f%%"))
        ax.set_title(title)
        ax.set_ylabel("%" if as_pct else title)
        ax.legend(loc="best", fontsize=8.3)

    _save_fig(
        fig,
        out_dir,
        "07_team_size_and_structure",
        args.format,
        milestones=milestones,
        cutoff_ts=cutoff_ts,
    )


def plot_08_joint_excess_vs_ref_invalidity(
    merged: Optional[pd.DataFrame],
    cutoff_ts: pd.Timestamp,
    out_dir: Path,
    args: argparse.Namespace,
    milestones: Sequence[Dict[str, Any]],
) -> None:
    if merged is None or merged.empty:
        return
    if not {"llm_excess_words_per_1k", "ref_invalid_rate"}.issubset(merged.columns):
        return

    sub = merged[["month_ts", "llm_excess_words_per_1k", "ref_invalid_rate"]].dropna().copy()
    if len(sub) < 30:
        return

    fig, axes = plt.subplots(1, 2, figsize=(15, 5.8))
    fig.suptitle(
        f"Cross-Pass Relationship: LLM Excess Words vs. Invalid Reference Rate (N = {len(sub):,})",
        fontsize=13,
        fontweight="bold",
        y=1.02,
    )

    bins = [-0.01, 0.0, 0.5, 1.5, 3.0, 1e9]
    labels = ["0", "0-0.5", "0.5-1.5", "1.5-3.0", ">3.0"]
    sub["excess_bin"] = pd.cut(sub["llm_excess_words_per_1k"], bins=bins, labels=labels)

    ax0 = axes[0]
    x = np.arange(len(labels))
    w = 0.36
    for offset, era_lbl, mask, clr in [
        (-w / 2, f"Pre {cutoff_ts.strftime('%Y-%m')}", sub["month_ts"] < cutoff_ts, PALETTE["pre"]),
        (w / 2, f"Post {cutoff_ts.strftime('%Y-%m')}", sub["month_ts"] >= cutoff_ts, PALETTE["post"]),
    ]:
        era = sub[mask]
        means, errs = [], []
        for b in labels:
            vals = era.loc[era["excess_bin"] == b, "ref_invalid_rate"] * 100.0
            if len(vals) >= 5:
                means.append(vals.mean())
                errs.append(1.96 * vals.std() / math.sqrt(len(vals)))
            else:
                means.append(np.nan)
                errs.append(0.0)
        ax0.bar(x + offset, means, width=w, yerr=errs, capsize=3, color=clr, alpha=0.82, label=era_lbl)

    ax0.set_xticks(x)
    ax0.set_xticklabels(labels)
    ax0.set_xlabel("LLM Excess Words per 1,000 Body Words")
    ax0.set_ylabel("Invalid / Unverified Reference Rate (%)")
    ax0.set_title("Reference Invalidity by Excess-Word Tier (Pre vs. Post)")
    ax0.yaxis.set_major_formatter(mticker.FormatStrFormatter("%.1f%%"))
    ax0.legend(loc="best")

    ax1 = axes[1]
    if "mean_match_score" in merged.columns:
        m2 = merged[["month_ts", "llm_excess_words_per_1k", "mean_match_score"]].dropna().copy()
        m2["excess_bin"] = pd.cut(m2["llm_excess_words_per_1k"], bins=bins, labels=labels)
        for offset, era_lbl, mask, clr in [
            (-w / 2, f"Pre {cutoff_ts.strftime('%Y-%m')}", m2["month_ts"] < cutoff_ts, PALETTE["pre"]),
            (w / 2, f"Post {cutoff_ts.strftime('%Y-%m')}", m2["month_ts"] >= cutoff_ts, PALETTE["post"]),
        ]:
            era = m2[mask]
            means, errs = [], []
            for b in labels:
                vals = era.loc[era["excess_bin"] == b, "mean_match_score"]
                if len(vals) >= 5:
                    means.append(vals.mean())
                    errs.append(1.96 * vals.std() / math.sqrt(len(vals)))
                else:
                    means.append(np.nan)
                    errs.append(0.0)
            ax1.bar(x + offset, means, width=w, yerr=errs, capsize=3, color=clr, alpha=0.82, label=era_lbl)
        ax1.set_xticks(x)
        ax1.set_xticklabels(labels)
        ax1.set_xlabel("LLM Excess Words per 1,000 Body Words")
        ax1.set_ylabel("Mean Bibliographic Match Score")
        ax1.set_title("Bibliographic Match Score by Excess-Word Tier")
        ax1.legend(loc="best")
    else:
        ax1.text(0.5, 0.5, "mean_match_score not present", ha="center", va="center", transform=ax1.transAxes)

    _save_fig(
        fig,
        out_dir,
        "08_joint_excess_vs_ref_invalidity",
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
        description="Standalone deep-dive plotting script for arXiv stylometric & reference validation CSVs.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--metrics-csv", type=str, default=None, help="Path to Pass 1 CSV.")
    parser.add_argument("--refs-csv", type=str, default=None, help="Path to Pass 2 CSV.")
    parser.add_argument("--output-dir", type=str, default="deep_dive_plots", help="Output directory.")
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
    merged = (
        join_p1_p2(df1, df2)
        if (df1 is not None and not df1.empty and df2 is not None and not df2.empty)
        else None
    )

    print(f"Generating deep-dive figures in {out_dir.resolve()} ...")
    plot_01_quantile_trajectories(df1, df2, cutoff_ts, out_dir, args, milestones)
    plot_02_annual_ridgeline_distributions(df1, cutoff_ts, out_dir, args, milestones)
    plot_03_did_event_study_lexicon(df1, cutoff_ts, out_dir, args, milestones)
    plot_04_body_vs_abstract_divergence(df1, cutoff_ts, out_dir, args, milestones)
    plot_05_ref_failure_mode_breakdown(df1, df2, cutoff_ts, out_dir, args, milestones)
    plot_06_field_mix_counterfactual(df1, cutoff_ts, out_dir, args, milestones)
    plot_07_team_size_and_structure(df1, cutoff_ts, out_dir, args, milestones)
    plot_08_joint_excess_vs_ref_invalidity(merged, cutoff_ts, out_dir, args, milestones)
    print(f"Done. Deep-dive figures saved to: {out_dir.resolve()}")


if __name__ == "__main__":
    main()
