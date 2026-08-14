"""
Model Explainability (Q4).

We run SHAP's exact TreeExplainer on the BOOSTING (XGBoost) model rather
than on the heterogeneous voting/stacking ensembles. This is a deliberate,
defensible choice: TreeExplainer computes exact Shapley values for tree
ensembles in polynomial time, whereas explaining a stacking/voting ensemble
of heterogeneous models would require the much slower, approximate
KernelExplainer. XGBoost is consistently among the top-2 performing models
in this pipeline, so it is a faithful stand-in for "the best model's"
reasoning. This trade-off is documented in ethics_and_explainability.md.
"""
import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
from sklearn.model_selection import train_test_split

from src import config
from src.preprocessing import transform_with_fitted_pipeline

plt.style.use("seaborn-v0_8-whitegrid")


def _get_feature_names(fitted_pipeline):
    return fitted_pipeline.named_steps["column_transform"].get_feature_names_out()


def load_explainer():
    pipeline = joblib.load(config.BOOSTING_MODEL_PATH)
    clf = pipeline.named_steps["clf"]
    explainer = shap.TreeExplainer(clf)
    return pipeline, clf, explainer


def explain_single_record(raw_row: pd.DataFrame):
    """raw_row: single-row DataFrame with RAW_FEATURES columns.
    Returns (shap Explanation, feature_names, transformed_row)."""
    pipeline, clf, explainer = load_explainer()
    X_t = transform_with_fitted_pipeline(pipeline, raw_row)
    feature_names = _get_feature_names(pipeline)
    sv = explainer(X_t)
    return sv, feature_names, X_t


def main():
    df = pd.read_csv(config.RAW_DATA_PATH)
    X = df[config.RAW_FEATURES]
    y = df[config.TARGET]
    X_train, X_temp, y_train, y_temp = train_test_split(
        X, y, test_size=0.4, stratify=y, random_state=config.RANDOM_STATE
    )
    _, X_test, _, y_test = train_test_split(
        X_temp, y_temp, test_size=0.5, stratify=y_temp, random_state=config.RANDOM_STATE
    )

    pipeline, clf, explainer = load_explainer()
    X_test_t = transform_with_fitted_pipeline(pipeline, X_test)
    feature_names = _get_feature_names(pipeline)

    sv = explainer(X_test_t)
    sv.feature_names = list(feature_names)

    # ---- Global explanation: beeswarm summary plot ----
    plt.figure(figsize=(9, 7))
    shap.summary_plot(sv, X_test_t, feature_names=feature_names, show=False)
    plt.title("Global Explainability — SHAP Summary (Boosting / XGBoost)")
    plt.tight_layout()
    plt.savefig(f"{config.FIG_DIR}/05_shap_global_summary.png", dpi=150, bbox_inches="tight")
    plt.close()

    # ---- Global explanation: mean |SHAP| bar chart ----
    plt.figure(figsize=(8, 6))
    shap.summary_plot(sv, X_test_t, feature_names=feature_names, plot_type="bar", show=False)
    plt.title("Global Feature Importance — Mean |SHAP value|")
    plt.tight_layout()
    plt.savefig(f"{config.FIG_DIR}/06_shap_global_bar.png", dpi=150, bbox_inches="tight")
    plt.close()

    # ---- Local explanation: highest-risk prediction in test set ----
    y_proba = pipeline.predict_proba(X_test)[:, 1]
    idx_high = int(np.argmax(y_proba))
    idx_border = int(np.argmin(np.abs(y_proba - 0.5)))

    for tag, idx in [("highest_risk", idx_high), ("borderline_case", idx_border)]:
        plt.figure(figsize=(9, 6))
        shap.plots.waterfall(sv[idx], show=False, max_display=10)
        plt.title(f"Local Explanation — {tag.replace('_', ' ').title()} "
                  f"(predicted risk {y_proba[idx]:.1%})")
        plt.tight_layout()
        plt.savefig(f"{config.FIG_DIR}/07_shap_local_{tag}.png", dpi=150, bbox_inches="tight")
        plt.close()

    print(f"SHAP figures saved to {config.FIG_DIR}")
    print(f"Highest-risk test record index {idx_high}, predicted prob {y_proba[idx_high]:.3f}")
    print(f"Borderline test record index {idx_border}, predicted prob {y_proba[idx_border]:.3f}")


if __name__ == "__main__":
    main()
