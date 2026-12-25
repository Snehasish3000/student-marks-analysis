"""Week 1 Exploratory Data Analysis of the Students Performance in Exams dataset."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

DATA_FILENAME = "StudentsPerformance.csv"
PASS_THRESHOLD = 40
SCORE_COLUMNS = ["math score", "reading score", "writing score"]
DERIVED_SCORE_COLUMNS = ["total score", "average score"]
ALL_SCORE_COLUMNS = SCORE_COLUMNS + DERIVED_SCORE_COLUMNS
CATEGORICAL_COLUMNS = [
    "gender",
    "race/ethnicity",
    "parental level of education",
    "lunch",
    "test preparation course",
]
EDUCATION_ORDER = [
    "high school",
    "some high school",
    "some college",
    "associate's degree",
    "bachelor's degree",
    "master's degree",
]
EDUCATION_LABELS = {
    "high school": "High School",
    "some high school": "Some High School",
    "some college": "Some College",
    "associate's degree": "Associate's Degree",
    "bachelor's degree": "Bachelor's Degree",
    "master's degree": "Master's Degree",
}
# 'none' in 'test preparation course' is a valid category (no prep course taken),
# so sentinel detection deliberately excludes it for that column.
BASE_SENTINEL_TOKENS = {"?", "n/a", "na", "null", "nan", "-", "--", "missing", "unknown"}
GENERAL_SENTINEL_TOKENS = BASE_SENTINEL_TOKENS | {"none"}
SENTINEL_EXCLUSIONS: dict[str, set[str]] = {"test preparation course": {"none"}}
EXTREME_CHECK_INDEX = 59
CHART_DPI = 200
PALETTE_OKABE_ITO = ["#0072B2", "#E69F00", "#009E73", "#D55E00", "#CC79A7", "#56B4E9"]


def get_base_dir() -> Path:
    """Resolve the project root directory relative to this script."""
    return Path(__file__).resolve().parent


def load_dataset(data_path: Path) -> pd.DataFrame:
    """Load the CSV dataset from a relative path or fail with a clear message."""
    if not data_path.is_file():
        raise FileNotFoundError(
            f"Dataset not found at '{data_path}'. Place '{DATA_FILENAME}' in the "
            "repository root directory before running this script."
        )
    return pd.read_csv(data_path)


def inspect_dataset(df: pd.DataFrame) -> None:
    """Print schema details, sample rows, info, and categorical distributions."""
    print("=== Initial Dataset Inspection ===")
    print(f"Shape: {df.shape[0]} rows x {df.shape[1]} columns")
    print(f"Columns: {df.columns.tolist()}")
    print("\nData Types:")
    print(df.dtypes.to_string())
    print("\nFirst 5 Rows:")
    print(df.head(5).to_string())
    print("\nLast 5 Rows:")
    print(df.tail(5).to_string())
    print("\nDataset Info:")
    df.info()
    print("\nUnique Value Counts:")
    print(df.nunique().to_string())
    print("\nCategorical Value Distributions:")
    for col in CATEGORICAL_COLUMNS:
        if col in df.columns:
            counts = df[col].value_counts(dropna=False)
            print(f"\n  [{col}] (n={int(counts.sum())})")
            for category, count in counts.items():
                print(f"    {category}: {count}")


def clean_dataset(df: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Audit and defensively clean raw records without discarding valid categories.

    Preserves literal 'none' in 'test preparation course', audits nulls, blank
    strings, sentinel tokens, duplicates, and [0, 100] score bounds, and applies
    imputation or deduplication only when anomalies are actually present.
    """
    cleaned = df.copy()
    rows_before = len(cleaned)
    whitespace_fixes = 0
    blank_strings_found = 0
    sentinel_tokens_found = 0
    sentinel_details: dict[str, dict[str, int]] = {}

    for col in cleaned.select_dtypes(include=["object", "string"]).columns:
        non_null_mask = cleaned[col].notna()
        raw_values = cleaned.loc[non_null_mask, col].astype(str)
        stripped_values = raw_values.str.strip()
        whitespace_fixes += int((raw_values != stripped_values).sum())
        cleaned.loc[non_null_mask, col] = stripped_values

        blank_mask = stripped_values.eq("")
        blank_count = int(blank_mask.sum())
        if blank_count > 0:
            blank_strings_found += blank_count
            cleaned.loc[blank_mask.index[blank_mask], col] = np.nan

        allowed_exclusions = SENTINEL_EXCLUSIONS.get(col, set())
        active_sentinels = GENERAL_SENTINEL_TOKENS - allowed_exclusions
        lower_values = stripped_values.str.lower()
        sentinel_mask = lower_values.isin(active_sentinels)
        sentinel_count = int(sentinel_mask.sum())
        if sentinel_count > 0:
            sentinel_tokens_found += sentinel_count
            sentinel_details[col] = (
                lower_values[sentinel_mask].value_counts().astype(int).to_dict()
            )
            cleaned.loc[sentinel_mask.index[sentinel_mask], col] = np.nan

    for col in SCORE_COLUMNS:
        if col in cleaned.columns:
            cleaned[col] = pd.to_numeric(cleaned[col], errors="coerce")

    nulls_before_imputation = int(cleaned.isna().sum().sum())
    numeric_imputed = 0
    categorical_imputed = 0

    # Conditional imputation runs only if missing or coerced values actually exist.
    if nulls_before_imputation > 0:
        for col in SCORE_COLUMNS:
            if col in cleaned.columns and cleaned[col].isna().any():
                missing_count = int(cleaned[col].isna().sum())
                cleaned[col] = cleaned[col].fillna(float(cleaned[col].median()))
                numeric_imputed += missing_count
        for col in CATEGORICAL_COLUMNS:
            if col in cleaned.columns and cleaned[col].isna().any():
                missing_count = int(cleaned[col].isna().sum())
                mode_series = cleaned[col].mode(dropna=True)
                if not mode_series.empty:
                    cleaned[col] = cleaned[col].fillna(mode_series.iloc[0])
                    categorical_imputed += missing_count

    for col in SCORE_COLUMNS:
        if col in cleaned.columns and (cleaned[col] % 1 == 0).all():
            cleaned[col] = cleaned[col].astype("int64")

    duplicates_found = int(cleaned.duplicated().sum())
    duplicates_removed = 0
    if duplicates_found > 0:
        cleaned = cleaned.drop_duplicates().copy()
        duplicates_removed = rows_before - len(cleaned)

    out_of_range_mask = pd.Series(False, index=cleaned.index)
    for col in SCORE_COLUMNS:
        if col in cleaned.columns:
            out_of_range_mask |= (cleaned[col] < 0) | (cleaned[col] > 100)
    out_of_range_rows = int(out_of_range_mask.sum())

    test_prep_none_count = (
        int((cleaned["test preparation course"] == "none").sum())
        if "test preparation course" in cleaned.columns
        else 0
    )

    audit_report: dict[str, Any] = {
        "rows_before": rows_before,
        "rows_after": len(cleaned),
        "rows_dropped": rows_before - len(cleaned),
        "whitespace_trimmed": whitespace_fixes,
        "blank_strings_detected": blank_strings_found,
        "sentinel_tokens_detected": sentinel_tokens_found,
        "sentinel_details": sentinel_details,
        "nulls_detected": nulls_before_imputation,
        "numeric_values_imputed": numeric_imputed,
        "categorical_values_imputed": categorical_imputed,
        "duplicates_detected": duplicates_found,
        "duplicates_removed": duplicates_removed,
        "out_of_range_rows": out_of_range_rows,
        "test_prep_none_preserved": test_prep_none_count,
        "row_59_retained": EXTREME_CHECK_INDEX in cleaned.index,
    }
    return cleaned, audit_report


def format_audit_report(audit_report: dict[str, Any]) -> pd.DataFrame:
    """Convert the cleaning audit dictionary into a concise display DataFrame."""
    rows = [
        ("Rows before cleaning", audit_report["rows_before"]),
        ("Rows after cleaning", audit_report["rows_after"]),
        ("Rows dropped", audit_report["rows_dropped"]),
        ("Whitespace cells trimmed", audit_report["whitespace_trimmed"]),
        ("Blank strings detected", audit_report["blank_strings_detected"]),
        ("Sentinel missing tokens detected", audit_report["sentinel_tokens_detected"]),
        ("Null values detected", audit_report["nulls_detected"]),
        ("Numeric values imputed (median)", audit_report["numeric_values_imputed"]),
        ("Categorical values imputed (mode)", audit_report["categorical_values_imputed"]),
        ("Duplicate rows detected", audit_report["duplicates_detected"]),
        ("Duplicate rows removed", audit_report["duplicates_removed"]),
        ("Out-of-range score rows (<0 or >100)", audit_report["out_of_range_rows"]),
        ("Valid 'none' rows preserved (test prep)", audit_report["test_prep_none_preserved"]),
        (f"Extreme record index {EXTREME_CHECK_INDEX} retained", audit_report["row_59_retained"]),
    ]
    return pd.DataFrame(rows, columns=["audit_check", "value"])


def add_derived_features(df: pd.DataFrame, pass_threshold: int = PASS_THRESHOLD) -> pd.DataFrame:
    """Add total score, rounded average score, and benchmark pass/fail indicator."""
    enriched = df.copy()
    score_matrix = enriched[SCORE_COLUMNS].to_numpy(dtype=np.float64)
    enriched["total score"] = score_matrix.sum(axis=1).astype("int64")
    enriched["average score"] = np.round(score_matrix.mean(axis=1), 2)
    enriched["passed_all_subjects"] = np.all(score_matrix >= pass_threshold, axis=1)
    return enriched


def print_extreme_value_check(df: pd.DataFrame) -> None:
    """Display valid low and high boundary records, including row index 59."""
    print("\n=== Extreme-Value Audit Table ===")
    cols = [
        "gender",
        "race/ethnicity",
        "parental level of education",
        "lunch",
        "test preparation course",
        "math score",
        "reading score",
        "writing score",
        "total score",
        "average score",
    ]
    low_idx = df["total score"].nsmallest(3).index.tolist()
    if EXTREME_CHECK_INDEX in df.index and EXTREME_CHECK_INDEX not in low_idx:
        low_idx.insert(0, EXTREME_CHECK_INDEX)
    high_idx = df["total score"].nlargest(3).index.tolist()
    subset = df.loc[low_idx + high_idx, cols].copy()
    subset["record_flag"] = [
        "valid_low_outlier_retained"
        if idx == EXTREME_CHECK_INDEX
        else ("perfect_300" if df.loc[idx, "total score"] == 300 else "low_tail")
        for idx in subset.index
    ]
    print(subset.to_string())


def compute_summary_statistics(df: pd.DataFrame) -> pd.DataFrame:
    """Compute descriptive statistics using NumPy on raw numeric arrays."""
    records: list[dict[str, float | int | str]] = []
    for col in ALL_SCORE_COLUMNS:
        if col == "average score":
            # Compute unrounded per-student mean so summary metrics avoid double rounding.
            arr = df[SCORE_COLUMNS].to_numpy(dtype=np.float64).mean(axis=1)
        else:
            arr = df[col].to_numpy(dtype=np.float64)
        q1, q3 = np.percentile(arr, [25, 75])
        records.append(
            {
                "metric": col,
                "count": int(arr.size),
                "mean": round(float(np.mean(arr)), 2),
                "median": round(float(np.median(arr)), 2),
                # Sample standard deviation (ddof=1) aligns with pandas.Series.std().
                "std": round(float(np.std(arr, ddof=1)), 2),
                "min": round(float(np.min(arr)), 2),
                "Q1_25%": round(float(q1), 2),
                "Q3_75%": round(float(q3), 2),
                "IQR": round(float(q3 - q1), 2),
                "max": round(float(np.max(arr)), 2),
                "perfect_scores": int(
                    np.sum(arr == (300.0 if col == "total score" else 100.0))
                ),
            }
        )
    return pd.DataFrame(records).set_index("metric")


def compute_pass_summary(df: pd.DataFrame, pass_threshold: int = PASS_THRESHOLD) -> pd.DataFrame:
    """Calculate subject-wise and all-three-subject pass counts and percentages."""
    total_students = len(df)
    rows: list[dict[str, int | float | str]] = []
    for col in SCORE_COLUMNS:
        passed_count = int((df[col] >= pass_threshold).sum())
        rows.append(
            {
                "criterion": f"{col} >= {pass_threshold}",
                "passed_count": passed_count,
                "total_students": total_students,
                "pass_rate_pct": round(100.0 * passed_count / total_students, 1),
            }
        )
    all_passed = int(df["passed_all_subjects"].sum())
    rows.append(
        {
            "criterion": f"all three subjects >= {pass_threshold}",
            "passed_count": all_passed,
            "total_students": total_students,
            "pass_rate_pct": round(100.0 * all_passed / total_students, 1),
        }
    )
    return pd.DataFrame(rows).set_index("criterion")


def build_grouped_summaries(
    df: pd.DataFrame,
) -> tuple[dict[str, pd.DataFrame], pd.DataFrame]:
    """Generate per-factor groupby tables and one flat CSV-ready combined table."""
    work = df.copy()
    work["average_raw"] = work[SCORE_COLUMNS].to_numpy(dtype=np.float64).mean(axis=1)
    target_cols = SCORE_COLUMNS + ["average_raw"]
    grouped_tables: dict[str, pd.DataFrame] = {}
    flat_frames: list[pd.DataFrame] = []

    ordered_factors = [
        "gender",
        "test preparation course",
        "lunch",
        "race/ethnicity",
        "parental level of education",
    ]
    for factor in ordered_factors:
        agg_df = work.groupby(factor, observed=True)[target_cols].agg(
            ["count", "mean", "min", "max"]
        )
        agg_df = agg_df.rename(columns={"average_raw": "average score"}, level=0)
        if factor == "parental level of education":
            agg_df = agg_df.reindex(EDUCATION_ORDER)
        agg_df = agg_df.round(2)
        grouped_tables[factor] = agg_df

        flat = agg_df.copy()
        flat.columns = [f"{metric}_{stat}" for metric, stat in flat.columns]
        flat = flat.reset_index().rename(columns={factor: "category"})
        flat.insert(0, "group_by", factor)
        flat_frames.append(flat)

    combined_flat = pd.concat(flat_frames, ignore_index=True)
    return grouped_tables, combined_flat


def configure_plot_style() -> None:
    """Apply clean, colorblind-safe publication styling to Matplotlib and Seaborn."""
    sns.set_theme(style="whitegrid", context="notebook")
    plt.rcParams.update(
        {
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.titlesize": 12,
            "axes.titleweight": "bold",
            "axes.labelsize": 10,
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "font.size": 9.5,
        }
    )


def plot_score_distributions(df: pd.DataFrame, output_path: Path) -> None:
    """Save a 3-panel histogram and KDE figure with mean and median markers."""
    fig, axes = plt.subplots(1, 3, figsize=(14.5, 4.6), sharey=True)
    labels = ["Math Score", "Reading Score", "Writing Score"]
    colors = [PALETTE_OKABE_ITO[0], PALETTE_OKABE_ITO[2], PALETTE_OKABE_ITO[1]]

    for ax, col, label, color in zip(axes, SCORE_COLUMNS, labels, colors):
        values = df[col].to_numpy(dtype=np.float64)
        mean_val = float(np.mean(values))
        median_val = float(np.median(values))
        sns.histplot(
            data=df,
            x=col,
            bins=20,
            kde=True,
            color=color,
            alpha=0.45,
            edgecolor="white",
            ax=ax,
        )
        ax.axvline(
            mean_val,
            color="#D55E00",
            linestyle="--",
            linewidth=1.8,
            label=f"Mean: {mean_val:.2f}",
        )
        ax.axvline(
            median_val,
            color="#111111",
            linestyle=":",
            linewidth=1.8,
            label=f"Median: {median_val:.2f}",
        )
        ax.set_title(label)
        ax.set_xlabel("Score (0-100 points)")
        ax.set_ylabel("Number of Students" if ax is axes[0] else "")
        ax.set_xlim(0, 100)
        ax.legend(loc="upper left", frameon=True, fontsize=8.5)

    fig.suptitle(
        "Score Distributions Across Exam Subjects (n = 1,000)",
        fontsize=14,
        fontweight="bold",
        y=1.02,
    )
    fig.tight_layout()
    fig.savefig(output_path, dpi=CHART_DPI, bbox_inches="tight")
    plt.close(fig)


def plot_prep_and_lunch_impact(df: pd.DataFrame, output_path: Path) -> None:
    """Save side-by-side grouped bar charts comparing test prep and lunch groups."""
    fig, axes = plt.subplots(1, 2, figsize=(13.2, 5.4), sharey=True)
    subject_labels = {
        "math score": "Math",
        "reading score": "Reading",
        "writing score": "Writing",
    }
    panels = [
        (
            "test preparation course",
            ["none", "completed"],
            "Mean Scores by Test Preparation Course",
        ),
        ("lunch", ["free/reduced", "standard"], "Mean Scores by Lunch Type"),
    ]
    bar_colors = [PALETTE_OKABE_ITO[5], PALETTE_OKABE_ITO[0]]

    for ax, (group_col, order, title) in zip(axes, panels):
        melted = df.melt(
            id_vars=group_col,
            value_vars=SCORE_COLUMNS,
            var_name="subject",
            value_name="score",
        )
        melted["subject"] = melted["subject"].map(subject_labels)
        summary = (
            melted.groupby(["subject", group_col], observed=True)["score"]
            .mean()
            .reset_index()
        )
        sns.barplot(
            data=summary,
            x="subject",
            y="score",
            hue=group_col,
            order=["Math", "Reading", "Writing"],
            hue_order=order,
            palette=bar_colors,
            ax=ax,
        )
        for container in ax.containers:
            ax.bar_label(container, fmt="%.1f", padding=3, fontsize=8.5)
        ax.set_title(title)
        ax.set_xlabel("Exam Subject")
        ax.set_ylabel("Mean Score (0-100 points)" if ax is axes[0] else "")
        ax.set_ylim(0, 92)
        ax.legend(
            title=group_col.title(),
            loc="upper center",
            ncol=2,
            frameon=True,
            fontsize=8.5,
        )

    fig.suptitle(
        "Mean Subject Scores by Test Preparation and Lunch Status",
        fontsize=14,
        fontweight="bold",
        y=1.02,
    )
    fig.tight_layout()
    fig.savefig(output_path, dpi=CHART_DPI, bbox_inches="tight")
    plt.close(fig)


def plot_parental_education_boxplot(df: pd.DataFrame, output_path: Path) -> None:
    """Save an ordered boxplot of student average score by parental education."""
    fig, ax = plt.subplots(figsize=(11.2, 5.5))
    display_labels = [EDUCATION_LABELS[level] for level in EDUCATION_ORDER]
    grouped_data = [
        df.loc[df["parental level of education"] == level, "average score"].to_numpy()
        for level in EDUCATION_ORDER
    ]
    # Matplotlib boxplot avoids Seaborn palette-without-hue deprecations across versions.
    box = ax.boxplot(
        grouped_data,
        patch_artist=True,
        widths=0.58,
        medianprops={"color": "#111111", "linewidth": 1.8},
        flierprops={
            "marker": "o",
            "markersize": 4,
            "alpha": 0.55,
            "markerfacecolor": "#555555",
            "markeredgecolor": "none",
        },
    )
    for patch, color in zip(box["boxes"], PALETTE_OKABE_ITO):
        patch.set_facecolor(color)
        patch.set_alpha(0.82)
        patch.set_edgecolor("#333333")
        patch.set_linewidth(1.0)

    ax.set_xticks(range(1, len(EDUCATION_ORDER) + 1))
    ax.set_xticklabels(display_labels, rotation=18, ha="right")
    ax.set_title("Student Average Score by Parental Level of Education", pad=12)
    ax.set_xlabel("Parental Level of Education (Ordered by Attainment)")
    ax.set_ylabel("Average Score Across Three Subjects (0-100 points)")
    ax.set_ylim(0, 108)
    ax.grid(axis="x", visible=False)

    for idx, values in enumerate(grouped_data, start=1):
        med = float(np.median(values))
        ax.text(
            idx,
            med + 1.8,
            f"{med:.1f}",
            ha="center",
            va="bottom",
            fontsize=8,
            fontweight="bold",
            color="#111111",
            bbox={
                "boxstyle": "round,pad=0.16",
                "facecolor": "white",
                "edgecolor": "none",
                "alpha": 0.85,
            },
        )

    fig.tight_layout()
    fig.savefig(output_path, dpi=CHART_DPI, bbox_inches="tight")
    plt.close(fig)


def plot_correlation_heatmap(corr_matrix: pd.DataFrame, output_path: Path) -> None:
    """Save an annotated Pearson correlation heatmap across the three exam scores."""
    fig, ax = plt.subplots(figsize=(6.4, 5.2))
    renamed = corr_matrix.rename(
        index={"math score": "Math", "reading score": "Reading", "writing score": "Writing"},
        columns={"math score": "Math", "reading score": "Reading", "writing score": "Writing"},
    )
    sns.heatmap(
        renamed,
        annot=True,
        fmt=".4f",
        cmap="YlGnBu",
        vmin=0.70,
        vmax=1.00,
        square=True,
        linewidths=1.0,
        linecolor="white",
        cbar_kws={"label": "Pearson Correlation (r)"},
        ax=ax,
    )
    ax.set_title("Pearson Correlation Across Exam Scores", pad=12)
    ax.set_xlabel("Exam Subject")
    ax.set_ylabel("Exam Subject")
    ax.tick_params(axis="y", rotation=0)
    fig.tight_layout()
    fig.savefig(output_path, dpi=CHART_DPI, bbox_inches="tight")
    plt.close(fig)


def run_pipeline() -> None:
    """Execute the end-to-end Week 1 student marks analysis workflow."""
    base_dir = get_base_dir()
    data_path = base_dir / DATA_FILENAME
    outputs_dir = base_dir / "outputs"
    charts_dir = outputs_dir / "charts"
    charts_dir.mkdir(parents=True, exist_ok=True)

    raw_df = load_dataset(data_path)
    inspect_dataset(raw_df)

    cleaned_df, audit_report = clean_dataset(raw_df)
    print("\n=== Defensive Data Cleaning Audit ===")
    print(format_audit_report(audit_report).to_string(index=False))
    print(
        f"\nAudit result: {audit_report['nulls_detected']} nulls found, "
        f"{audit_report['rows_dropped']} rows dropped."
    )

    enriched_df = add_derived_features(cleaned_df, pass_threshold=PASS_THRESHOLD)
    print_extreme_value_check(enriched_df)

    summary_stats = compute_summary_statistics(enriched_df)
    print("\n=== Core Statistical Summary (NumPy + Pandas) ===")
    print(summary_stats.to_string())

    display_cols = [
        "gender",
        "race/ethnicity",
        "parental level of education",
        "lunch",
        "test preparation course",
        "math score",
        "reading score",
        "writing score",
        "total score",
        "average score",
    ]
    print("\n=== Top 5 Students by Total Score ===")
    print(
        enriched_df.sort_values(
            ["total score", "math score", "reading score"], ascending=False
        )
        .head(5)[display_cols]
        .to_string()
    )
    print("\n=== Bottom 5 Students by Total Score ===")
    print(
        enriched_df.sort_values(
            ["total score", "math score", "reading score"], ascending=True
        )
        .head(5)[display_cols]
        .to_string()
    )

    perfect_all = enriched_df[
        (enriched_df["math score"] == 100)
        & (enriched_df["reading score"] == 100)
        & (enriched_df["writing score"] == 100)
    ]
    print(
        f"\nStudents scoring 100 in all three subjects: {len(perfect_all)} "
        f"(indices: {perfect_all.index.tolist()})"
    )

    print(f"\n=== Pass Rate Summary (Benchmark Threshold >= {PASS_THRESHOLD}) ===")
    print(
        "The dataset defines no official pass grade; 40/100 is used as the "
        "evaluation benchmark."
    )
    pass_summary = compute_pass_summary(enriched_df, pass_threshold=PASS_THRESHOLD)
    print(pass_summary.to_string())

    grouped_tables, grouped_flat = build_grouped_summaries(enriched_df)
    for factor, table in grouped_tables.items():
        print(f"\n=== Grouped Summary by {factor} ===")
        print(table.to_string())

    corr_matrix = enriched_df[SCORE_COLUMNS].corr(method="pearson")
    print("\n=== Pearson Correlation Matrix ===")
    print(corr_matrix.round(4).to_string())

    configure_plot_style()
    plot_score_distributions(enriched_df, charts_dir / "01_score_distributions.png")
    plot_prep_and_lunch_impact(enriched_df, charts_dir / "02_prep_and_lunch_impact.png")
    plot_parental_education_boxplot(
        enriched_df, charts_dir / "03_parental_education_boxplot.png"
    )
    plot_correlation_heatmap(
        corr_matrix, charts_dir / "04_score_correlation_heatmap.png"
    )

    enriched_df.to_csv(outputs_dir / "cleaned_students_performance.csv", index=False)
    summary_stats.to_csv(outputs_dir / "summary_statistics.csv")
    grouped_flat.to_csv(outputs_dir / "grouped_summary.csv", index=False)
    print("\n=== Exported Artifacts ===")
    for path in sorted(outputs_dir.rglob("*")):
        if path.is_file():
            print(f"  {path.relative_to(base_dir)}")


if __name__ == "__main__":
    run_pipeline()
