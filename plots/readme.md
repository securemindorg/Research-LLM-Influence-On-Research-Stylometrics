# arXiv Stylometric & Reference Validation Plotting Suite — Figure Reference Guide

This document describes and displays every figure generated across the three plotting scripts in the analysis pipeline:

1. **`plot_trends.py` (Pass 3A — Core Longitudinal Trends & Statistical Tests)**
2. **`plot_deep_dive.py` (Pass 3B — Distributional, Tail, Counterfactual & Forensics Plots)**
3. **`plot_heatmaps_and_diagnostics.py` (Pass 3C — Heatmaps, Correlation Shifts, Rolling Cutoffs & ECDFs)**

All longitudinal plots include vertical reference markers for the primary analysis cutoff (default: `2022-11`, ChatGPT release) and key writing/tooling milestones (`Grammarly Release` `2009-07`, `WriteLaTeX Release` `2014-01`, `Grammarly Wide Adoption` `2016-01`, `Overleaf Launch` `2018-09`, and `Claude Code 1st Release` `2025-02`), accompanied by a figure-level key.

---

## 1. `plot_trends.py` — Core Longitudinal Trends & Before/After Statistics

### 1.1 Overview Dashboard (`01_overview_dashboard.png`)
![Overview Dashboard](./01_overview_dashboard.png)

* **Layout:** 2 × 3 multi-panel summary dashboard.
* **Metrics Plotted:** Flesch Reading Ease (`fre`), Lexical Diversity (`mattr_100`), Shannon Character Entropy (`shannon_char_entropy`), Passive Voice Ratio (`passive_voice_ratio`), LLM Excess Words per 1k (`llm_excess_words_per_1k`), and Live Reference Validity Rate (`ref_validity_rate` from Pass 2, falling back to `ref_count` from Pass 1).
* **Visual Elements:** Monthly/quarterly means with 95% confidence interval ribbons, centered rolling smoothing curves, pre- vs. post-cutoff segmented linear trend lines, and summary annotation boxes showing pre-cutoff mean, post-cutoff mean, and net change ($\Delta$).
* **Purpose:** High-level executive overview of major stylometric and citation-integrity shifts across the entire corpus.

---

### 1.2 Readability Trends (`02_readability_trends.png`)
![Readability Trends](./02_readability_trends.png)

* **Layout:** 2 × 2 grid.
* **Metrics Plotted:** Flesch Reading Ease (`fre`), Flesch-Kincaid Grade Level (`fkgl`), Coleman-Liau Index (`cli`), and Gunning Fog Index (`fog`).
* **Purpose:** Tracks whether academic prose became simpler, more standardized, or more complex across editorial-tool and generative-AI eras.

---

### 1.3 Lexical Diversity & Entropy (`03_lexical_diversity_and_entropy.png`)
![Lexical Diversity and Entropy](./03_lexical_diversity_and_entropy.png)

* **Layout:** 2 × 3 grid.
* **Metrics Plotted:** Moving-Average Type-Token Ratio (`mattr_100`), Yule's K (`yules_k`), Hapax Legomena Ratio (`hapax_ratio`), Shannon Character Entropy (`shannon_char_entropy`), Shannon Word Entropy (`shannon_word_entropy`), and Average Word Length (`avg_word_length`).
* **Purpose:** Evaluates vocabulary richness, repetition, and information density over time.

---

### 1.4 Sentence Structure & Burstiness (`04_sentence_structure_and_burstiness.png`)
![Sentence Structure and Burstiness](./04_sentence_structure_and_burstiness.png)

* **Layout:** 2 × 2 grid.
* **Metrics Plotted:** Average Sentence Length (`avg_sentence_length`), Sentence Length Standard Deviation (`sentence_length_std`), Sentence Length Interquartile Range (`sentence_length_iqr`), and Complex Word Ratio (`complex_word_ratio`, $\ge 3$ syllables).
* **Purpose:** Measures syntactic uniformity ("burstiness"—variation in sentence length), a classic indicator of LLM-generated or heavily LLM-polished prose.

---

### 1.5 Voice, Stance & Punctuation (`05_voice_stance_and_punctuation.png`)
![Voice, Stance, and Punctuation](./05_voice_stance_and_punctuation.png)

* **Layout:** 2 × 3 grid.
* **Metrics Plotted:** Passive Voice Ratio (`passive_voice_ratio`), First-Person Plural per 1k words (`first_person_plural_per_1k`), Hedging Words per 1k (`hedging_per_1k`), Booster Words per 1k (`booster_per_1k`), Em/En Dashes per 1k (`dash_per_1k`), and Semicolons per 1k (`semicolon_per_1k`).
* **Purpose:** Captures rhetorical stance, authorial voice, and punctuation habits (such as em-dash frequency) over time.

---

### 1.6 LLM Excess Lexicon vs. Neutral Control Lexicon (`06_llm_excess_vs_control_words.png`)
![LLM Excess vs Control Words](./06_llm_excess_vs_control_words.png)

* **Layout:** 1 × 3 grid.
* **Metrics Plotted:**
  1. Raw rate of LLM-overrepresented vocabulary (`llm_excess_words_per_1k`).
  2. Raw rate of neutral academic control vocabulary (`control_words_per_1k`).
  3. Both series indexed to their pre-cutoff mean (`Pre-Cutoff = 100`).
* **Purpose:** Placebo/falsification check verifying that spikes in LLM-associated vocabulary are not driven by general growth in standard academic terminology.

---

### 1.7 Body vs. Abstract Control Check (`07_body_vs_abstract_control.png`)
![Body vs Abstract Control](./07_body_vs_abstract_control.png)

* **Layout:** 2 × 2 grid comparing Full Body vs. Abstract-Only values on the same axes.
* **Metrics Plotted:** `fre` vs. `abstract_fre`, `fkgl` vs. `abstract_fkgl`, `mattr_100` vs. `abstract_mattr_100`, and `passive_voice_ratio` vs. `abstract_passive_ratio`.
* **Purpose:** Clean-prose robustness check ensuring body-text trends are not artifacts of LaTeX equations, tables, or boilerplate formatting.

---

### 1.8 Authorship & Structural Signals (`08_authorship_and_structure.png`)
![Authorship and Structure](./08_authorship_and_structure.png)

* **Layout:** 2 × 3 grid.
* **Metrics Plotted:** Estimated Author Count (`author_count`), Page Count (`page_count`), Body Word Count (`word_count`), Share of Papers with Code URL (`has_code_url`), Share with Appendix (`has_appendix`), and Share with Limitations/Ethics Sections (`has_limitations_or_ethics`).
* **Purpose:** Tracks macro-structural changes in paper length, collaboration size, reproducibility links, and standardized compliance sections.

---

### 1.9 Confounders & Discipline Mix (`09_confounders_and_discipline_mix.png`)
![Confounders and Discipline Mix](./09_confounders_and_discipline_mix.png)

* **Layout:** 2 × 2 diagnostic grid.
* **Metrics Plotted:**
  1. Monthly analyzed paper volume (`count`).
  2. Stacked area chart of primary arXiv discipline shares (`arxiv_primary_group`).
  3. Alphabetic character ratio (`alpha_char_ratio`).
  4. Single-character token ratio (`single_char_token_ratio`, math/OCR noise proxy).
* **Purpose:** Corpus-health and confounder check to identify shifts in field composition (e.g., CS growth) or text-extraction quality.

---

### 1.10 Discipline-Stratified Stylometric Trends (`10_discipline_stratified_trends.png`)
![Discipline Stratified Trends](./10_discipline_stratified_trends.png)

* **Layout:** 2 × 2 grid with separate trend lines for the top 5 primary arXiv disciplines.
* **Metrics Plotted:** `fre`, `mattr_100`, `llm_excess_words_per_1k`, and `passive_voice_ratio`.
* **Purpose:** Confirms whether stylometric shifts occur *within* individual disciplines rather than solely from changing discipline shares.

---

### 1.11 Offline References & Recency (`11_offline_references_and_recency.png`)
![Offline References and Recency](./11_offline_references_and_recency.png)

* **Layout:** 2 × 3 grid (Pass 1 offline bibliography metrics).
* **Metrics Plotted:** Reference Count (`ref_count`), Mean Citation Age (`ref_mean_age`), DOI Count (`doi_count`), arXiv Citation Count (`arxiv_ref_count`), Future-Year Reference Flags (`ref_future_year_flags`), and Malformed DOI Flags (`ref_malformed_doi_flags`).
* **Purpose:** Evaluates bibliography size, citation recency, and structural formatting errors before live external API validation.

---

### 1.12 Live Reference Validation (`12_live_reference_validation.png`)
![Live Reference Validation](./12_live_reference_validation.png)

* **Layout:** 2 × 3 grid (Pass 2 live CrossRef, arXiv, and OpenAlex validation).
* **Metrics Plotted:** Overall Reference Validity Rate (`ref_validity_rate`), DOI Validity Rate (`doi_valid_rate`), arXiv Citation Validity Rate (`arxiv_valid_rate`), Free-Text Entry Verification Rate (`entry_verified_rate`), Share of Papers with $\ge 1$ Invalid/Unverified Reference (`has_any_invalid_ref`), and Share with $\ge 2$ Invalid/Unverified References (`has_multiple_invalid_refs`).
* **Purpose:** Tracks real-world citation verifiability and potential reference hallucination rates over time.

---

### 1.13 Reference Validation by Discipline (`13_ref_validation_by_discipline.png`)
![Reference Validation by Discipline](./13_ref_validation_by_discipline.png)

* **Layout:** 1 × 2 grid stratified across the top 5 disciplines in Pass 2.
* **Metrics Plotted:** `ref_validity_rate` and `has_any_invalid_ref`.
* **Purpose:** Examines how citation validity and unverified reference rates differ across scientific fields.

---

### 1.14 Stylometry vs. Reference Validity (`14_stylometry_vs_ref_validity.png`)
![Stylometry vs Reference Validity](./14_stylometry_vs_ref_validity.png)

* **Layout:** 1 × 2 cross-pass diagnostic (inner-joined Pass 1 + Pass 2 papers).
* **Panels:**
  1. Grouped bar chart of `ref_invalid_rate` across bins of `llm_excess_words_per_1k` (`0`, `0-0.5`, `0.5-1.5`, `1.5-3.0`, `>3.0`), comparing pre-cutoff vs. post-cutoff papers.
  2. Horizontal bar chart of Spearman rank correlations ($\rho$) between 14 Pass 1 paper features and `ref_invalid_rate`.
* **Purpose:** Tests whether papers exhibiting stronger LLM stylometric markers also exhibit higher rates of invalid or unverified citations.

---

### 1.15 Before vs. After Effect Sizes (`15_before_after_effect_sizes.png`)
![Before vs After Effect Sizes](./15_before_after_effect_sizes.png)

* **Layout:** Horizontal forest plot of standardized effect sizes.
* **Metrics Plotted:** Cohen's $d$ ($\text{Post} - \text{Pre}$) with 95% confidence intervals across 31 key Pass 1 and Pass 2 metrics, sorted by effect magnitude.
* **Purpose:** Unified comparison of which stylometric, structural, and bibliographic features experienced the largest standardized shifts after the cutoff.

---

## 2. `plot_deep_dive.py` — Distributional, Tail, Counterfactual & Forensics Plots

### 2.1 Quantile Trajectories (`01_quantile_trajectories.png`)
![Quantile Trajectories](./01_quantile_trajectories.png)

* **Layout:** 2 × 2 grid of longitudinal percentile trajectories (`p10`, `p25`, `p50` median, `p75`, `p90`, `p99`).
* **Metrics Plotted:** `llm_excess_words_per_1k`, `mattr_100`, `sentence_length_std`, and `ref_invalid_rate`.
* **Purpose:** Separates uniform corpus-wide shifts (where `p50` moves) from heavy-tail adoption (where `p90` and `p99` surge while the median moves modestly).

---

### 2.2 Annual Ridgeline Distributions (`02_annual_ridgeline_distributions.png`)
![Annual Ridgeline Distributions](./02_annual_ridgeline_distributions.png)

* **Layout:** Multi-column stacked annual kernel density (KDE) ridge plot across publication years (blue = pre-cutoff years, red = post-cutoff years).
* **Metrics Plotted:** `llm_excess_words_per_1k`, `mattr_100`, and `sentence_length_std`.
* **Purpose:** Visualizes full distribution shapes year-by-year to detect skewness changes, variance compression, or emerging bimodal subpopulations.

---

### 2.3 Difference-in-Differences Event Study (`03_did_event_study_lexicon.png`)
![Difference-in-Differences Event Study](./03_did_event_study_lexicon.png)

* **Layout:** Single wide event-study time series.
* **Metrics Plotted:** Monthly spread `llm_excess_words_per_1k - control_words_per_1k` centered at the pre-cutoff baseline (`0`), with 95% confidence ribbons and rolling smoothing.
* **Purpose:** Difference-in-differences style diagnostic testing parallel pre-trends and post-cutoff divergence between LLM-favored and neutral academic lexicons.

---

### 2.4 Within-Paper Body vs. Abstract Divergence (`04_body_vs_abstract_divergence.png`)
![Body vs Abstract Divergence](./04_body_vs_abstract_divergence.png)

* **Layout:** 2 × 2 grid of within-paper paired differences (`abstract_metric - body_metric`).
* **Metrics Plotted:** `abstract_fre - fre`, `abstract_fkgl - fkgl`, `abstract_mattr_100 - mattr_100`, and `abstract_passive_ratio - passive_voice_ratio`.
* **Purpose:** Tests whether authors disproportionately polish or generate abstracts relative to full manuscript bodies.

---

### 2.5 Reference Failure-Mode Breakdown (`05_ref_failure_mode_breakdown.png`)
![Reference Failure-Mode Breakdown](./05_ref_failure_mode_breakdown.png)

* **Layout:** 2 × 3 grid of specific citation failure mechanisms.
* **Metrics Plotted:** Invalid DOIs per paper (`dois_invalid`), Invalid arXiv IDs per paper (`arxiv_refs_invalid`), Unverified Free-Text Entries per paper (`entries_unverified`), Mean Bibliographic Match Score (`mean_match_score`), Future-Year Reference Flags (`ref_future_year_flags`), and Malformed DOI Flags (`ref_malformed_doi_flags`).
* **Purpose:** Distinguishes routine formatting typos (malformed DOIs) from plausible-looking but unverifiable citations.

---

### 2.6 Field-Mix Counterfactual (`06_field_mix_counterfactual.png`)
![Field-Mix Counterfactual](./06_field_mix_counterfactual.png)

* **Layout:** 2 × 2 grid comparing **Observed** trajectories against a **Fixed-2019 Discipline-Mix Counterfactual** (reweighting each month's discipline means by 2019 field proportions).
* **Metrics Plotted:** `fre`, `mattr_100`, `llm_excess_words_per_1k`, and `passive_voice_ratio`.
* **Purpose:** Directly quantifies and rules out field-composition drift (e.g., rising share of Computer Science preprints) as the driver of observed trends.

---

### 2.7 Team Size & Structure Stratification (`07_team_size_and_structure.png`)
![Team Size and Structure](./07_team_size_and_structure.png)

* **Layout:** 2 × 2 grid stratified by estimated author count (`Solo (1)`, `Small Team (2-4)`, `Large Team (5+)`).
* **Metrics Plotted:** `llm_excess_words_per_1k`, `has_code_url`, `has_limitations_or_ethics`, and `mattr_100`.
* **Purpose:** Investigates whether solo authors or large collaborative teams exhibit stronger stylometric or structural shifts.

---

### 2.8 Joint Excess Words vs. Reference Invalidity (`08_joint_excess_vs_ref_invalidity.png`)
![Joint Excess vs Reference Invalidity](./08_joint_excess_vs_ref_invalidity.png)

* **Layout:** 1 × 2 cross-pass grouped bar chart (Pre vs. Post cutoff across `llm_excess_words_per_1k` tiers).
* **Metrics Plotted:** `ref_invalid_rate` (left) and `mean_match_score` (right).
* **Purpose:** Evaluates how both reference invalidity and bibliographic match quality vary across LLM excess-word intensity tiers before and after the cutoff.

---

## 3. `plot_heatmaps_and_diagnostics.py` — Heatmaps, Correlation Shifts, Rolling Cutoffs & ECDFs

### 3.1 Feature-by-Year Heatmap (`01_feature_by_year_heatmap.png`)
![Feature by Year Heatmap](./01_feature_by_year_heatmap.png)

* **Layout:** Annotated matrix heatmap (rows = 24 stylometric, structural, and reference-validation metrics; columns = publication years).
* **Values Plotted:** Within-metric row-normalized z-scores (clipped to $[-2.5, +2.5]$).
* **Purpose:** Provides a holistic multi-year fingerprint showing which groups of metrics moved synchronously vs. independently.

---

### 3.2 Correlation & $\Delta\rho$ Shift Heatmaps (`02_correlation_and_delta_r_heatmaps.png`)
![Correlation and Delta R Heatmaps](./02_correlation_and_delta_r_heatmaps.png)

* **Layout:** 1 × 2 side-by-side correlation matrices across 12 core features.
* **Panels:**
  1. Overall Spearman rank correlation matrix ($\rho$).
  2. Correlation shift matrix ($\Delta\rho = \rho_{\text{post}} - \rho_{\text{pre}}$).
* **Purpose:** Reveals where structural couplings between writing style, authorship, code availability, and reference validity strengthened or broke after the cutoff.

---

### 3.3 Discipline × Metric Effect-Size Heatmap (`03_discipline_by_metric_effect_heatmap.png`)
![Discipline by Metric Effect Heatmap](./03_discipline_by_metric_effect_heatmap.png)

* **Layout:** Annotated matrix heatmap (rows = top 8 arXiv primary disciplines with sample sizes; columns = 12 key metrics).
* **Values Plotted:** Pre- vs. post-cutoff Cohen's $d$ printed inside each cell.
* **Purpose:** Pinpoints discipline-specific sensitivities (e.g., fields with larger shifts in `llm_excess_words_per_1k`, `has_code_url`, or `ref_invalid_rate`).

---

### 3.4 Year × Calendar-Month Seasonality Heatmap (`04_year_month_seasonality_heatmap.png`)
![Year Month Seasonality Heatmap](./04_year_month_seasonality_heatmap.png)

* **Layout:** 1 × 2 calendar grid heatmaps (rows = publication years; columns = `Jan` through `Dec`).
* **Metrics Plotted:** `llm_excess_words_per_1k` (Pass 1) and `ref_invalid_rate` (Pass 2).
* **Purpose:** Separates recurring seasonal/conference-deadline cycles from abrupt mid-year regime shifts.

---

### 3.5 Rolling Candidate-Cutoff Cohen's $d$ (`05_rolling_cutoff_cohens_d.png`)
![Rolling Cutoff Cohens D](./05_rolling_cutoff_cohens_d.png)

* **Layout:** Single multi-series sensitivity curve.
* **Metrics Plotted:** Cohen's $d$ ($\ge t$ vs. $< t$) computed at every candidate split month $t$ across the timeline for `llm_excess_words_per_1k`, `mattr_100`, `sentence_length_std`, `fre`, and `ref_invalid_rate`.
* **Purpose:** Tests sensitivity to the chosen cutoff date and identifies where cumulative pre/post divergence peaks.

---

### 3.6 2D Joint Density Contour Shift (`06_joint_2d_density_shift.png`)
![Joint 2D Density Shift](./06_joint_2d_density_shift.png)

* **Layout:** 1 × 2 overlaid 2D kernel density contour plots comparing pre-cutoff (dashed blue contours) vs. post-cutoff (solid red contours) papers.
* **Pairs Plotted:**
  1. `llm_excess_words_per_1k` vs. `sentence_length_std` (Burstiness).
  2. `llm_excess_words_per_1k` vs. `ref_invalid_rate` (joined Pass 1 + Pass 2).
* **Purpose:** Visualizes joint movement in two-dimensional feature space—such as simultaneous migration toward higher excess-word rates and lower sentence burstiness.

---

### 3.7 Coding-Agent & CS Structural Footprint (`07_coding_agent_structural_footprint.png`)
![Coding Agent Structural Footprint](./07_coding_agent_structural_footprint.png)

* **Layout:** 2 × 3 grid comparing Computer Science (`cs`) vs. all other fields (`non-cs`).
* **Metrics Plotted:** `has_code_url`, `has_appendix`, `has_limitations_or_ethics`, `figure_mention_count`, and `table_mention_count`.
* **Purpose:** Isolates structural and reproducibility-artifact trends in CS relative to non-CS disciplines, particularly around coding-assistant and agentic coding milestones.

---

### 3.8 Empirical Cumulative Distribution Functions (`08_ecdf_distribution_comparison.png`)
![ECDF Distribution Comparison](./08_ecdf_distribution_comparison.png)

* **Layout:** 2 × 3 grid of Empirical Cumulative Distribution Functions (ECDFs) comparing pre-cutoff (dashed blue) vs. post-cutoff (solid red) distributions.
* **Metrics Plotted:** `llm_excess_words_per_1k`, `mattr_100`, `sentence_length_std`, `ref_invalid_rate`, and `mean_match_score`.
* **Purpose:** Bin-free distributional comparison allowing direct read-off of cumulative shifts at any quantile threshold.
