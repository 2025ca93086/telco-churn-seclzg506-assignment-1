"""Exploratory data analysis of the cleaned Telco data.

Runs as the 1.4-eda step of flows/data_pipeline.py, after ingestion and
pre-processing. To run it on its own, from the project root:  python -m src.eda

Writes charts to reports/figures/ and the numbers behind them to reports/tables/.
"""

from itertools import combinations

import matplotlib

matplotlib.use("Agg")  # draw to files; no display needed on a server

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.ticker import MultipleLocator, PercentFormatter
from scipy import stats

from src.ingest import ROOT, ingest
from src.preprocess import clean

FIGURES = ROOT / "reports" / "figures"
TABLES = ROOT / "reports" / "tables"

NUMERIC = ["tenure", "MonthlyCharges", "TotalCharges"]
NUMERIC_LABELS = {
    "tenure": "Tenure (months)",
    "MonthlyCharges": "Monthly charges ($)",
    "TotalCharges": "Total charges ($)",
}
TENURE_BINS = [-1, 12, 24, 48, 72]
TENURE_LABELS = ["0-12", "13-24", "25-48", "49-72"]
KEY_CATEGORIES = [
    "Contract", "InternetService", "PaymentMethod",
    "OnlineSecurity", "TechSupport", "SeniorCitizen",
]

# Colour-blind-safe pair; each outcome keeps its colour in every chart.
BLUE, ORANGE = "#257de0", "#f47230"
INK, MUTED, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
SEQUENTIAL = LinearSegmentedColormap.from_list("blues", ["#cce3fd", "#257de0", "#0e3d7e"])
DIVERGING = LinearSegmentedColormap.from_list("blue_red", ["#257de0", "#efefef", "#ec4647"])

STYLE = {
    "font.family": "sans-serif",
    "font.sans-serif": ["Segoe UI", "DejaVu Sans"],
    "text.color": INK,
    "axes.labelcolor": MUTED,
    "axes.edgecolor": AXIS,
    "axes.titlesize": 11,
    "axes.titleweight": "bold",
    "axes.titlelocation": "left",
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.axisbelow": True,
    "grid.color": GRID,
    "xtick.color": MUTED,
    "ytick.color": MUTED,
    "figure.titlesize": 14,
    "figure.titleweight": "bold",
}


# ---------- tables ----------

def is_churn(df):
    return df["Churn"] == "Yes"


def categorical_columns(df):
    return [c for c in df.columns if c not in NUMERIC + ["customerID", "Churn"]]


def churn_rates(df):
    """Customers and churn rate for every value of every categorical column."""
    parts = []
    for col in categorical_columns(df):
        table = is_churn(df).groupby(df[col]).agg(customers="size", churn_rate="mean")
        table = table.rename_axis("value").reset_index()
        table.insert(0, "feature", col)
        parts.append(table)
    return pd.concat(parts, ignore_index=True)


def association_stats(counts):
    """Return chi-square statistics and bias-corrected Cramer's V for a contingency table."""
    chi2, p_value, _, _ = stats.chi2_contingency(counts, correction=False)
    n = counts.to_numpy().sum()
    rows, cols = counts.shape
    if n <= 1 or min(rows, cols) <= 1:
        return chi2, p_value, np.nan

    phi2 = chi2 / n
    phi2_corrected = max(0, phi2 - ((cols - 1) * (rows - 1)) / (n - 1))
    rows_corrected = rows - ((rows - 1) ** 2) / (n - 1)
    cols_corrected = cols - ((cols - 1) ** 2) / (n - 1)
    denominator = min(cols_corrected - 1, rows_corrected - 1)
    cramers_v = np.sqrt(phi2_corrected / denominator) if denominator > 0 else np.nan
    return chi2, p_value, cramers_v


def categorical_tests(df):
    """Test each categorical feature against churn using corrected Cramer's V."""
    rows = []
    for col in categorical_columns(df):
        counts = pd.crosstab(df[col], df["Churn"])
        chi2, p, v = association_stats(counts)
        rows.append({"feature": col, "cramers_v": v, "chi2": chi2, "p_value": p})
    return pd.DataFrame(rows).sort_values("cramers_v", ascending=False, ignore_index=True)


def categorical_pair_tests(df):
    """Test every pair of categorical features using chi-square and corrected Cramer's V."""
    rows = []
    columns = categorical_columns(df)
    for feature_a, feature_b in combinations(columns, 2):
        counts = pd.crosstab(df[feature_a], df[feature_b])
        chi2, p_value, v = association_stats(counts)
        rows.append({
            "feature_a": feature_a,
            "feature_b": feature_b,
            "cramers_v": v,
            "chi2": chi2,
            "p_value": p_value,
        })
    return pd.DataFrame(rows).sort_values("cramers_v", ascending=False, ignore_index=True)


def numeric_tests(df):
    """Compare churned and retained customers on each numeric column.

    Uses the Mann-Whitney U test because the columns are not normally distributed.
    prob_churned_higher is the chance that a random churned customer has a higher
    value than a random retained one (0.5 = no difference).
    """
    churned = is_churn(df)
    rows = []
    for col in NUMERIC:
        a, b = df.loc[churned, col], df.loc[~churned, col]
        u, p = stats.mannwhitneyu(a, b, alternative="two-sided")
        q1, q3 = df[col].quantile([0.25, 0.75])
        iqr = q3 - q1
        outliers = ((df[col] < q1 - 1.5 * iqr) | (df[col] > q3 + 1.5 * iqr)).sum()
        rows.append({
            "feature": col,
            "median_churned": a.median(),
            "median_retained": b.median(),
            "prob_churned_higher": u / (len(a) * len(b)),
            "p_value": p,
            "iqr_outliers": outliers,
        })
    return pd.DataFrame(rows)


def numeric_categorical_tests(df):
    """Measure numeric-categorical association with correlation ratio (eta)."""
    rows = []
    columns = categorical_columns(df) + ["Churn"]
    for categorical in columns:
        for numeric in NUMERIC:
            values = df[[categorical, numeric]].dropna()
            groups = values.groupby(categorical)[numeric].agg(["count", "mean"])
            total_ss = ((values[numeric] - values[numeric].mean()) ** 2).sum()
            between_ss = (
                groups["count"] * (groups["mean"] - values[numeric].mean()) ** 2
            ).sum()
            eta = np.sqrt(between_ss / total_ss) if total_ss > 0 else np.nan
            rows.append({"categorical": categorical, "numeric": numeric, "eta": eta})
    return pd.DataFrame(rows)


def contract_by_tenure(df):
    """Customers and churn rate for each contract and tenure band."""
    band = pd.cut(df["tenure"], TENURE_BINS, labels=TENURE_LABELS).rename("tenure_band")
    grouped = is_churn(df).groupby([df["Contract"], band], observed=False)
    return grouped.agg(customers="size", churn_rate="mean").reset_index()


def tenure_churn_rates(df):
    """Calculate overall customer counts and churn rates for each tenure band."""
    band = pd.cut(df["tenure"], TENURE_BINS, labels=TENURE_LABELS).rename("tenure_band")
    return (
        is_churn(df)
        .groupby(band, observed=False)
        .agg(customers="size", churn_rate="mean")
        .reset_index()
    )


def correlations(df, method="spearman"):
    """Correlate numeric features and binary-encoded churn using the requested method."""
    data = df[NUMERIC].assign(Churn=is_churn(df).astype(int))
    return data.corr(method=method)


# ---------- charts ----------

def save(fig, name):
    path = FIGURES / name
    fig.savefig(path, dpi=150, facecolor="white", bbox_inches="tight")
    plt.close(fig)
    return path


def plot_churn_by_category(rates, overall):
    fig, axes = plt.subplots(2, 3, figsize=(14, 6.4), sharex=True, layout="constrained")
    for ax, col in zip(axes.flat, KEY_CATEGORIES):
        data = rates[rates["feature"] == col].sort_values("churn_rate")
        bars = ax.barh(data["value"], data["churn_rate"], height=0.13 * len(data), color=BLUE)
        ax.bar_label(bars, fmt=lambda v: f"{v:.0%}", padding=4, color=INK,
                     bbox={"facecolor": "white", "edgecolor": "none", "pad": 1})
        ax.axvline(overall, color=MUTED, linewidth=1.5, linestyle=(0, (4, 3)), zorder=1.5)
        ax.set_title(col)
        ax.set_xlim(0, 0.55)
        ax.xaxis.set_major_formatter(PercentFormatter(1))
        ax.tick_params(length=0)
    fig.suptitle(f"Churn rate by customer group (dashed line: overall rate, {overall:.1%})",
                 x=0.01, ha="left")
    return save(fig, "01_churn_by_category.png")


def plot_numeric_distributions(df):
    churned = is_churn(df)
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.2), layout="constrained")
    for ax, col in zip(axes, NUMERIC):
        bins = np.linspace(df[col].min(), df[col].max(), 25)
        for mask, label, color in [(~churned, "Retained", BLUE), (churned, "Churned", ORANGE)]:
            values = df.loc[mask, col]
            # Weights make each group sum to 100%, so different sizes compare fairly.
            share = np.full(len(values), 1 / len(values))
            ax.hist(values, bins, weights=share, histtype="stepfilled", color=color, alpha=0.1)
            ax.hist(values, bins, weights=share, histtype="step", color=color,
                    linewidth=2, label=label)
        ax.set_title(NUMERIC_LABELS[col])
        ax.yaxis.set_major_locator(MultipleLocator(0.05))
        ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
        ax.grid(axis="y")
        ax.tick_params(length=0)
    axes[0].set_ylabel("Share of group")
    handles = [plt.Line2D([], [], color=c, linewidth=2) for c in (BLUE, ORANGE)]
    axes[-1].legend(handles, ["Retained", "Churned"], frameon=False)
    fig.suptitle("Churned customers are newer and pay more per month", x=0.01, ha="left")
    return save(fig, "02_numeric_distributions.png")


def plot_numeric_boxplots(df):
    churned = is_churn(df)
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.2), layout="constrained")
    groups = [(~churned, "Retained", BLUE), (churned, "Churned", ORANGE)]
    for ax, col in zip(axes, NUMERIC):
        boxes = ax.boxplot(
            [df.loc[mask, col] for mask, _, _ in groups],
            labels=[label for _, label, _ in groups],
            patch_artist=True,
        )
        for box, (_, _, color) in zip(boxes["boxes"], groups):
            box.set_facecolor(color)
            box.set_alpha(0.55)
        ax.set_title(NUMERIC_LABELS[col])
        ax.grid(axis="y")
        ax.tick_params(length=0)
    fig.suptitle("Numeric distributions by churn status", x=0.01, ha="left")
    return save(fig, "06_numeric_boxplots.png")


def plot_categorical_counts(df):
    columns = [c for c in df.columns if c not in NUMERIC + ["customerID"]]
    ncols = 3
    nrows = int(np.ceil(len(columns) / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(15, 3.2 * nrows), layout="constrained")
    for ax, col in zip(axes.flat, columns):
        counts = df[col].value_counts(dropna=False).sort_values(ascending=True)
        bars = ax.barh(counts.index.astype(str), counts.values, color=BLUE)
        ax.bar_label(bars, padding=3, fmt="{:,.0f}")
        ax.set_title(col)
        ax.set_xlabel("Customers")
        ax.tick_params(length=0)
    for ax in axes.flat[len(columns):]:
        ax.set_visible(False)
    fig.suptitle("Customer counts by categorical feature", x=0.01, ha="left")
    return save(fig, "07_categorical_counts.png")


def plot_target_distribution(df):
    counts = df["Churn"].value_counts().reindex(["No", "Yes"], fill_value=0)
    total = counts.sum()
    fig, ax = plt.subplots(figsize=(6, 4), layout="constrained")
    bars = ax.bar(counts.index, counts.values, color=[BLUE, ORANGE])
    ax.bar_label(
        bars,
        labels=[f"{count:,} ({count / total:.1%})" for count in counts],
        padding=4,
    )
    ax.set_ylabel("Customers")
    ax.set_title("Target distribution: churn")
    ax.set_ylim(0, counts.max() * 1.15)
    ax.tick_params(length=0)
    return save(fig, "08_target_distribution.png")


def plot_numeric_scatter(df):
    pairs = [("tenure", "MonthlyCharges"), ("tenure", "TotalCharges"),
             ("MonthlyCharges", "TotalCharges")]
    churned = is_churn(df)
    fig, axes = plt.subplots(1, len(pairs), figsize=(15, 4.5), layout="constrained")
    for ax, (x_col, y_col) in zip(axes, pairs):
        for mask, label, color in [(~churned, "Retained", BLUE), (churned, "Churned", ORANGE)]:
            ax.scatter(
                df.loc[mask, x_col],
                df.loc[mask, y_col],
                label=label,
                color=color,
                alpha=0.35,
                s=12,
                edgecolors="none",
            )
        ax.set_xlabel(NUMERIC_LABELS[x_col])
        ax.set_ylabel(NUMERIC_LABELS[y_col])
        ax.grid(True)
        ax.tick_params(length=0)
    axes[-1].legend(frameon=False)
    fig.suptitle("Numeric feature relationships by churn status", x=0.01, ha="left")
    return save(fig, "09_numeric_scatter.png")


def plot_contract_by_tenure(table):
    rates = table.pivot(index="Contract", columns="tenure_band", values="churn_rate")
    counts = table.pivot(index="Contract", columns="tenure_band", values="customers")
    fig, ax = plt.subplots(figsize=(8.5, 3.8), layout="constrained")
    ax.pcolormesh(rates, cmap=SEQUENTIAL, vmin=0, vmax=0.55, edgecolor="white", linewidth=2)
    for (i, j), rate in np.ndenumerate(rates.to_numpy()):
        ax.text(j + 0.5, i + 0.5, f"{rate:.0%}\nn = {counts.iat[i, j]:,}", ha="center",
                va="center", color="white" if rate > 0.25 else INK)
    ax.set_xticks(np.arange(len(rates.columns)) + 0.5, rates.columns)
    ax.set_yticks(np.arange(len(rates.index)) + 0.5, rates.index)
    ax.invert_yaxis()
    ax.set_xlabel("Tenure (months)")
    ax.spines[:].set_visible(False)
    ax.tick_params(length=0)
    ax.set_title("Churn rate by contract and tenure (n = customers)", fontsize=13)
    return save(fig, "03_contract_by_tenure.png")


def plot_tenure_churn_rates(table):
    fig, ax = plt.subplots(figsize=(7, 4), layout="constrained")
    bars = ax.bar(table["tenure_band"].astype(str), table["churn_rate"], color=BLUE)
    ax.bar_label(
        bars,
        labels=[
            f"{rate:.1%}\n(n={customers:,})"
            for rate, customers in zip(table["churn_rate"], table["customers"])
        ],
        padding=4,
    )
    ax.set_xlabel("Tenure (months)")
    ax.set_ylabel("Churn rate")
    ax.yaxis.set_major_formatter(PercentFormatter(1))
    ax.set_ylim(0, max(table["churn_rate"]) * 1.2)
    ax.set_title("Overall churn rate by tenure group")
    ax.tick_params(length=0)
    ax.grid(axis="y")
    return save(fig, "13_tenure_churn_rates.png")


def plot_association(tests):
    data = tests.sort_values("cramers_v")
    fig, ax = plt.subplots(figsize=(8.5, 5.8), layout="constrained")
    bars = ax.barh(data["feature"], data["cramers_v"], height=0.55, color=BLUE)
    ax.bar_label(bars, fmt="%.2f", padding=4, color=INK)
    ax.set_xlabel("Bias-corrected Cramér's V (0 = no link, 1 = perfect link)")
    ax.tick_params(length=0)
    ax.set_title("How strongly each category is linked with churn", fontsize=13)
    return save(fig, "04_association_with_churn.png")


def plot_categorical_associations(tests, columns):
    matrix = pd.DataFrame(np.eye(len(columns)), index=columns, columns=columns)
    for row in tests.itertuples(index=False):
        matrix.loc[row.feature_a, row.feature_b] = row.cramers_v
        matrix.loc[row.feature_b, row.feature_a] = row.cramers_v

    fig, ax = plt.subplots(figsize=(12, 10), layout="constrained")
    mesh = ax.pcolormesh(
        matrix.to_numpy(), cmap=SEQUENTIAL, vmin=0, vmax=1,
        edgecolor="white", linewidth=1,
    )
    ticks = np.arange(len(columns)) + 0.5
    ax.set_xticks(ticks, columns, rotation=45, ha="right")
    ax.set_yticks(ticks, columns)
    ax.invert_yaxis()
    ax.spines[:].set_visible(False)
    ax.tick_params(length=0)
    fig.colorbar(mesh, ax=ax, shrink=0.8, label="Bias-corrected Cramér's V")
    ax.set_title("Associations between categorical features", fontsize=13)
    return save(fig, "11_categorical_associations.png")


def plot_numeric_categorical_associations(tests):
    matrix = tests.pivot(index="categorical", columns="numeric", values="eta")
    values = np.ma.masked_invalid(matrix.to_numpy(dtype=float))
    fig, ax = plt.subplots(figsize=(7, max(5, 0.35 * len(matrix)),), layout="constrained")
    mesh = ax.pcolormesh(
        values, cmap=SEQUENTIAL, vmin=0, vmax=1, edgecolor="white", linewidth=1,
    )
    for (i, j), eta in np.ndenumerate(matrix.to_numpy(dtype=float)):
        if np.isfinite(eta):
            ax.text(j + 0.5, i + 0.5, f"{eta:.2f}", ha="center", va="center",
                    color="white" if eta > 0.55 else INK)
    ax.set_xticks(np.arange(len(matrix.columns)) + 0.5, matrix.columns)
    ax.set_yticks(np.arange(len(matrix.index)) + 0.5, matrix.index)
    ax.invert_yaxis()
    ax.spines[:].set_visible(False)
    ax.tick_params(length=0)
    fig.colorbar(mesh, ax=ax, shrink=0.8, label="Correlation ratio (η)")
    ax.set_title("Numeric-categorical associations", fontsize=13)
    return save(fig, "12_numeric_categorical_associations.png")


def plot_correlations(corr, method, filename):
    fig, ax = plt.subplots(figsize=(6.4, 4.8), layout="constrained")
    mesh = ax.pcolormesh(corr, cmap=DIVERGING, vmin=-1, vmax=1, edgecolor="white", linewidth=2)
    for (i, j), r in np.ndenumerate(corr.to_numpy()):
        ax.text(j + 0.5, i + 0.5, f"{r:.2f}", ha="center", va="center",
                color="white" if abs(r) > 0.7 else INK)
    ticks = np.arange(len(corr)) + 0.5
    ax.set_xticks(ticks, corr.columns)
    ax.set_yticks(ticks, corr.index)
    ax.invert_yaxis()
    ax.spines[:].set_visible(False)
    ax.tick_params(length=0)
    fig.colorbar(mesh, ax=ax, shrink=0.8).outline.set_visible(False)
    ax.set_title(f"{method.title()} correlation", fontsize=13)
    return save(fig, filename)


# ---------- entry point ----------

def prepare(df):
    """Make the cleaned data easier to read in charts. Does not change the input."""
    df = df.copy()
    # Pre-processing keeps SeniorCitizen as 0/1; label it like the other Yes/No columns.
    if pd.api.types.is_numeric_dtype(df["SeniorCitizen"]):
        df["SeniorCitizen"] = df["SeniorCitizen"].map({0: "No", 1: "Yes"})
    return df


def run_eda(clean_df):
    """Create every table and chart from the cleaned data (output of src.preprocess.clean).

    Returns the tables and the chart paths.
    """
    df = prepare(clean_df)
    FIGURES.mkdir(parents=True, exist_ok=True)
    TABLES.mkdir(parents=True, exist_ok=True)

    tables = {
        "data_types": pd.DataFrame({
            "feature": clean_df.columns,
            "dtype": clean_df.dtypes.astype(str).values,
        }),
        "summary": df[NUMERIC].describe().T.rename_axis("feature").reset_index(),
        "churn_rates": churn_rates(df),
        "categorical_tests": categorical_tests(df),
        "categorical_pair_tests": categorical_pair_tests(df),
        "numeric_tests": numeric_tests(df),
        "numeric_categorical_tests": numeric_categorical_tests(df),
        "tenure_churn_rates": tenure_churn_rates(df),
        "contract_by_tenure": contract_by_tenure(df),
        "correlations": correlations(df, "spearman").rename_axis("feature").reset_index(),
        "pearson_correlations": correlations(df, "pearson").rename_axis("feature").reset_index(),
    }
    for name, table in tables.items():
        table.to_csv(TABLES / f"{name}.csv", index=False)

    with plt.rc_context(STYLE):
        figures = [
            plot_churn_by_category(tables["churn_rates"], is_churn(df).mean()),
            plot_numeric_distributions(df),
            plot_numeric_boxplots(df),
            plot_categorical_counts(df),
            plot_target_distribution(df),
            plot_numeric_scatter(df),
            plot_tenure_churn_rates(tables["tenure_churn_rates"]),
            plot_contract_by_tenure(tables["contract_by_tenure"]),
            plot_association(tables["categorical_tests"]),
            plot_categorical_associations(
                tables["categorical_pair_tests"], categorical_columns(df)
            ),
            plot_numeric_categorical_associations(tables["numeric_categorical_tests"]),
            plot_correlations(correlations(df, "spearman"), "Spearman", "05_correlations.png"),
            plot_correlations(
                correlations(df, "pearson"), "Pearson", "10_pearson_correlations.png"
            ),
        ]
    return tables, figures


def main():
    df, _ = clean(ingest())
    tables, figures = run_eda(df)

    print(f"Clean data: {df.shape[0]:,} rows x {df.shape[1]} columns, "
          f"{df.isna().sum().sum()} missing values")
    print(f"Churn rate: {is_churn(df).mean():.1%}")
    print("\ndata types")
    print(tables["data_types"].to_string(index=False))
    for name in ("numeric_tests", "categorical_tests"):
        print(f"\n{name}")
        print(tables[name].to_string(index=False, float_format="{:.3g}".format))
    print(f"\nSaved {len(figures)} charts to {FIGURES}")
    print(f"Saved {len(tables)} tables to {TABLES}")


if __name__ == "__main__":
    main()
