"""
Data Wrangling audit + EDA visualizations (Q2).
Run standalone: `python -m src.eda`
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from src import config
from src.features import add_engineered_features

plt.style.use("seaborn-v0_8-whitegrid")


def audit_missing_and_dupes(df: pd.DataFrame) -> pd.DataFrame:
    """Reproduces the zero-as-missing conversion just for auditing/plotting
    (training does this inside the pipeline, not here)."""
    audit = df.copy()
    for c in config.ZERO_AS_MISSING_COLS:
        audit[c] = audit[c].replace(0, np.nan)

    print("Duplicate rows:", df.duplicated().sum())
    print("\nMissing values after treating biological zeros as NaN:")
    print(audit.isna().sum())
    print("\nClass balance (Outcome):")
    print(df[config.TARGET].value_counts(normalize=True).round(3))
    return audit


def main():
    df = pd.read_csv(config.RAW_DATA_PATH)
    audit = audit_missing_and_dupes(df)

    # 1. Missingness bar chart
    miss = audit.isna().mean().sort_values(ascending=False)
    miss = miss[miss > 0]
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.bar(miss.index, miss.values * 100, color="#dc2626")
    ax.set_ylabel("% missing (biological zeros treated as NaN)")
    ax.set_title("Missing-Data Audit")
    plt.xticks(rotation=20)
    plt.tight_layout()
    plt.savefig(f"{config.FIG_DIR}/eda_01_missingness.png", dpi=150)
    plt.close()

    # 2. Class imbalance
    fig, ax = plt.subplots(figsize=(5, 4))
    counts = df[config.TARGET].value_counts().sort_index()
    ax.bar(["No Diabetes (0)", "Diabetes (1)"], counts.values,
           color=["#60a5fa", "#f87171"])
    for i, v in enumerate(counts.values):
        ax.text(i, v + 5, f"{v} ({v/len(df):.0%})", ha="center")
    ax.set_title("Class Imbalance in Target Variable")
    plt.tight_layout()
    plt.savefig(f"{config.FIG_DIR}/eda_02_class_balance.png", dpi=150)
    plt.close()

    # 3. Feature distributions by outcome
    fig, axes = plt.subplots(2, 4, figsize=(18, 8))
    for ax, col in zip(axes.ravel(), config.RAW_FEATURES):
        sns.kdeplot(data=df, x=col, hue=config.TARGET, fill=True, alpha=0.4, ax=ax)
        ax.set_title(col)
    plt.tight_layout()
    plt.savefig(f"{config.FIG_DIR}/eda_03_feature_distributions.png", dpi=150)
    plt.close()

    # 4. Correlation heatmap (raw + engineered features)
    enriched = add_engineered_features(df)
    numeric_cols = config.RAW_FEATURES + config.ENGINEERED_FEATURES + [config.TARGET]
    corr = enriched[numeric_cols].corr()
    fig, ax = plt.subplots(figsize=(10, 8))
    sns.heatmap(corr, annot=True, fmt=".2f", cmap="coolwarm", center=0, ax=ax)
    ax.set_title("Correlation Heatmap — Raw + Engineered Features")
    plt.tight_layout()
    plt.savefig(f"{config.FIG_DIR}/eda_04_correlation_heatmap.png", dpi=150)
    plt.close()

    # 5. Outlier boxplots
    fig, axes = plt.subplots(2, 4, figsize=(18, 8))
    for ax, col in zip(axes.ravel(), config.RAW_FEATURES):
        sns.boxplot(data=df, y=col, ax=ax, color="#93c5fd")
        ax.set_title(col)
    plt.tight_layout()
    plt.savefig(f"{config.FIG_DIR}/eda_05_outlier_boxplots.png", dpi=150)
    plt.close()

    print(f"\nEDA figures saved to {config.FIG_DIR}")


if __name__ == "__main__":
    main()
