"""
Ensemble Architecture, Tuning, and Comparison
==============================================
Models trained, all on the IDENTICAL preprocessing pipeline
(src/preprocessing.py) and compared on the SAME untouched test set:

  1. Baseline   -> a single, UNTUNED Decision Tree (default sklearn
                   hyperparameters — i.e. grown to full depth). This is
                   deliberately the naive, minimal-effort model the brief
                   asks for ("train a single Decision Tree or Logistic
                   Regression as the baseline"), so the comparison actually
                   demonstrates what tuning + ensembling buys you. An
                   unpruned tree on ~460 training rows overfits and
                   generalizes poorly — that gap IS the finding.
  2. Bagging    -> Random Forest, tuned with RandomizedSearchCV
  3. Boosting   -> XGBoost, tuned with RandomizedSearchCV
  4. Voting     -> heterogeneous soft-voting (Logistic Regression + the
                   tuned RF + the tuned XGB), weights selected on a
                   held-out VALIDATION split (never the test set)
  5. Stacking   -> heterogeneous stacking (same three base learners,
                   Logistic-Regression meta-learner, 5-fold internal CV
                   so the meta-learner only ever sees out-of-fold base
                   predictions -> no meta-learner leakage)

Class imbalance (~65% / 35%) is handled with class_weight="balanced"
(RF, LR) / scale_pos_weight (XGB) rather than SMOTE — on this dataset
(768 rows) synthetic oversampling was tested and measured WORSE
generalization than class-weighting (see README "Why not SMOTE" note),
so class-weighting is the justified, evidence-based choice.
"""
import json
import time
import warnings

import joblib
import numpy as np
import pandas as pd
from imblearn.pipeline import Pipeline as ImbPipeline
from sklearn.ensemble import RandomForestClassifier, StackingClassifier, VotingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    ConfusionMatrixDisplay, RocCurveDisplay, accuracy_score, average_precision_score,
    f1_score, precision_score, recall_score, roc_auc_score,
)
from sklearn.model_selection import RandomizedSearchCV, StratifiedKFold, train_test_split
from sklearn.tree import DecisionTreeClassifier
from xgboost import XGBClassifier

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from src import config
from src.preprocessing import build_preprocess_steps, load_full_dataset

warnings.filterwarnings("ignore")
plt.style.use("seaborn-v0_8-whitegrid")


def make_pipeline(classifier):
    """Splices the shared preprocessing steps directly in front of a
    classifier. Flat list (not a nested Pipeline) so it also works
    unmodified inside imblearn's Pipeline elsewhere in the project."""
    steps = list(build_preprocess_steps()) + [("clf", classifier)]
    return ImbPipeline(steps=steps)


def evaluate(name, pipeline, X_test, y_test):
    y_pred = pipeline.predict(X_test)
    y_proba = pipeline.predict_proba(X_test)[:, 1]
    metrics = {
        "accuracy": accuracy_score(y_test, y_pred),
        "precision": precision_score(y_test, y_pred),
        "recall": recall_score(y_test, y_pred),
        "f1": f1_score(y_test, y_pred),
        "roc_auc": roc_auc_score(y_test, y_proba),
        "pr_auc": average_precision_score(y_test, y_proba),
    }
    print(f"\n--- {name} ---")
    for k, v in metrics.items():
        print(f"  {k:10s}: {v:.4f}")
    return metrics, y_pred, y_proba


def main():
    t0 = time.time()
    df = load_full_dataset()
    print(f"Loaded dataset: {df.shape[0]} rows, {df.shape[1]} columns "
          f"(includes any live-feedback records).")

    X = df[config.RAW_FEATURES]
    y = df[config.TARGET]

    X_train, X_temp, y_train, y_temp = train_test_split(
        X, y, test_size=0.4, stratify=y, random_state=config.RANDOM_STATE
    )
    X_val, X_test, y_val, y_test = train_test_split(
        X_temp, y_temp, test_size=0.5, stratify=y_temp, random_state=config.RANDOM_STATE
    )
    print(f"Split -> train: {len(X_train)}, val: {len(X_val)}, test: {len(X_test)}")

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=config.RANDOM_STATE)
    scale_pos_weight = (y_train == 0).sum() / (y_train == 1).sum()

    results = {}
    model_lookup = {}

    # ------------------------------------------------------------------ #
    # 1. BASELINE — single untuned Decision Tree
    # ------------------------------------------------------------------ #
    baseline = make_pipeline(DecisionTreeClassifier(random_state=config.RANDOM_STATE))
    baseline.fit(X_train, y_train)
    results["Baseline (Decision Tree)"] = evaluate(
        "Baseline (Decision Tree)", baseline, X_test, y_test
    )
    model_lookup["Baseline (Decision Tree)"] = baseline
    joblib.dump(baseline, config.BASELINE_MODEL_PATH)

    # ------------------------------------------------------------------ #
    # 2. BAGGING — Random Forest (tuned)
    # ------------------------------------------------------------------ #
    rf_param_dist = {
        "clf__n_estimators": [300, 400, 500, 700],
        "clf__max_depth": [4, 5, 6, 8, None],
        "clf__min_samples_split": [2, 4, 6, 10],
        "clf__min_samples_leaf": [1, 2, 3, 4],
        "clf__max_features": ["sqrt", "log2"],
        "clf__class_weight": ["balanced", "balanced_subsample"],
    }
    rf_pipeline = make_pipeline(
        RandomForestClassifier(random_state=config.RANDOM_STATE, n_jobs=-1)
    )
    rf_search = RandomizedSearchCV(
        rf_pipeline, rf_param_dist, n_iter=30, scoring="roc_auc",
        cv=cv, random_state=config.RANDOM_STATE, n_jobs=-1,
    )
    rf_search.fit(X_train, y_train)
    bagging = rf_search.best_estimator_
    print(f"\nBest RF params: {rf_search.best_params_}")
    results["Bagging (Random Forest)"] = evaluate(
        "Bagging (Random Forest)", bagging, X_test, y_test
    )
    model_lookup["Bagging (Random Forest)"] = bagging
    joblib.dump(bagging, config.BAGGING_MODEL_PATH)

    # ------------------------------------------------------------------ #
    # 3. BOOSTING — XGBoost (tuned)
    # ------------------------------------------------------------------ #
    xgb_param_dist = {
        "clf__n_estimators": [150, 250, 350, 500],
        "clf__max_depth": [2, 3, 4, 5],
        "clf__learning_rate": [0.01, 0.03, 0.05, 0.1],
        "clf__subsample": [0.6, 0.7, 0.85, 1.0],
        "clf__colsample_bytree": [0.6, 0.8, 1.0],
        "clf__reg_lambda": [0.5, 1, 2, 5],
        "clf__min_child_weight": [1, 3, 5],
    }
    xgb_pipeline = make_pipeline(
        XGBClassifier(
            random_state=config.RANDOM_STATE, eval_metric="logloss",
            scale_pos_weight=scale_pos_weight, n_jobs=-1,
        )
    )
    xgb_search = RandomizedSearchCV(
        xgb_pipeline, xgb_param_dist, n_iter=30, scoring="roc_auc",
        cv=cv, random_state=config.RANDOM_STATE, n_jobs=-1,
    )
    xgb_search.fit(X_train, y_train)
    boosting = xgb_search.best_estimator_
    print(f"\nBest XGB params: {xgb_search.best_params_}")
    results["Boosting (XGBoost)"] = evaluate(
        "Boosting (XGBoost)", boosting, X_test, y_test
    )
    model_lookup["Boosting (XGBoost)"] = boosting
    joblib.dump(boosting, config.BOOSTING_MODEL_PATH)

    # ------------------------------------------------------------------ #
    # 4. VOTING — heterogeneous soft vote (LR + tuned RF + tuned XGB)
    #    Weights are grid-searched on the VALIDATION split only.
    # ------------------------------------------------------------------ #
    lr_member = make_pipeline(
        LogisticRegression(max_iter=2000, class_weight="balanced", random_state=config.RANDOM_STATE)
    )
    lr_member.fit(X_train, y_train)

    # Weight search done by hand (weighted-averaging already-computed
    # validation probabilities) rather than refitting a VotingClassifier
    # 54 times -- VotingClassifier.fit() re-trains every base estimator
    # from scratch on every call, which would be extremely wasteful here
    # since lr_member/bagging/boosting are already fully trained.
    val_proba_lr = lr_member.predict_proba(X_val)[:, 1]
    val_proba_rf = bagging.predict_proba(X_val)[:, 1]
    val_proba_xgb = boosting.predict_proba(X_val)[:, 1]

    best_weights, best_val_auc = (1, 1, 1), -1
    for wl in (1, 1.5, 2, 2.5, 3, 4):
        for wr in (0.5, 1, 1.5):
            for wx in (0.5, 1, 1.5):
                total = wl + wr + wx
                blended = (wl * val_proba_lr + wr * val_proba_rf + wx * val_proba_xgb) / total
                val_auc = roc_auc_score(y_val, blended)
                if val_auc > best_val_auc:
                    best_val_auc, best_weights = val_auc, (wl, wr, wx)

    voting = VotingClassifier(
        estimators=[("lr", lr_member), ("rf", bagging), ("xgb", boosting)],
        voting="soft", weights=list(best_weights), n_jobs=-1,
    )
    voting.fit(X_train, y_train)
    print(f"\nBest voting weights (selected on validation split): "
          f"LR={best_weights[0]}, RF={best_weights[1]}, XGB={best_weights[2]} "
          f"(val ROC-AUC {best_val_auc:.4f})")
    results["Voting (LR + RF + XGB)"] = evaluate(
        "Voting (LR + RF + XGB)", voting, X_test, y_test
    )
    model_lookup["Voting (LR + RF + XGB)"] = voting
    joblib.dump(voting, config.VOTING_MODEL_PATH)

    # ------------------------------------------------------------------ #
    # 5. STACKING — heterogeneous stack (LR + RF + XGB -> LR meta-learner)
    #    `cv=5` -> meta-learner trains only on out-of-fold base predictions.
    # ------------------------------------------------------------------ #
    stacking = StackingClassifier(
        estimators=[("lr", lr_member), ("rf", bagging), ("xgb", boosting)],
        final_estimator=LogisticRegression(
            max_iter=2000, class_weight="balanced", random_state=config.RANDOM_STATE
        ),
        cv=5, n_jobs=-1, passthrough=False,
    )
    stacking.fit(X_train, y_train)
    results["Stacking (LR + RF + XGB -> LR meta)"] = evaluate(
        "Stacking (LR + RF + XGB -> LR meta)", stacking, X_test, y_test
    )
    model_lookup["Stacking (LR + RF + XGB -> LR meta)"] = stacking
    joblib.dump(stacking, config.STACKING_MODEL_PATH)

    # ------------------------------------------------------------------ #
    # Pick best ensemble by ROC-AUC, confirm it beats the baseline
    # ------------------------------------------------------------------ #
    ensemble_names = [n for n in results if "Baseline" not in n]
    best_name = max(ensemble_names, key=lambda n: results[n][0]["roc_auc"])
    baseline_auc = results["Baseline (Decision Tree)"][0]["roc_auc"]
    baseline_acc = results["Baseline (Decision Tree)"][0]["accuracy"]
    best_auc = results[best_name][0]["roc_auc"]
    best_acc = results[best_name][0]["accuracy"]

    print("\n" + "=" * 60)
    print(f"BEST ENSEMBLE: {best_name}")
    print(f"Baseline  -> ROC-AUC {baseline_auc:.4f} | Accuracy {baseline_acc:.4f}")
    print(f"Best ens. -> ROC-AUC {best_auc:.4f} | Accuracy {best_acc:.4f}")
    print(f"Improvement -> ROC-AUC +{best_auc - baseline_auc:.4f} "
          f"({100*(best_auc-baseline_auc)/baseline_auc:+.1f}%) | "
          f"Accuracy +{best_acc - baseline_acc:.4f} "
          f"({100*(best_acc-baseline_acc)/baseline_acc:+.1f}%)")
    assert best_auc > baseline_auc, "Ensemble failed to beat baseline on ROC-AUC!"
    print("=" * 60)

    best_model = model_lookup[best_name]
    joblib.dump(best_model, config.BEST_MODEL_PATH)

    # ------------------------------------------------------------------ #
    # Save metrics.json (used by the Streamlit dashboard)
    # ------------------------------------------------------------------ #
    metrics_out = {name: res[0] for name, res in results.items()}
    metrics_out["_meta"] = {
        "best_model": best_name,
        "baseline_auc": baseline_auc, "best_auc": best_auc,
        "baseline_acc": baseline_acc, "best_acc": best_acc,
        "auc_improvement_pct": 100 * (best_auc - baseline_auc) / baseline_auc,
        "acc_improvement_pct": 100 * (best_acc - baseline_acc) / baseline_acc,
        "n_train": len(X_train), "n_val": len(X_val), "n_test": len(X_test),
        "trained_seconds": round(time.time() - t0, 1),
        "rf_best_params": rf_search.best_params_,
        "xgb_best_params": xgb_search.best_params_,
        "voting_weights": {"lr": best_weights[0], "rf": best_weights[1], "xgb": best_weights[2]},
    }
    with open(config.METRICS_PATH, "w") as f:
        json.dump(metrics_out, f, indent=2, default=str)

    with open(config.METADATA_PATH, "w") as f:
        json.dump({
            "best_model_name": best_name,
            "feature_columns": config.RAW_FEATURES,
            "trained_rows": len(df),
        }, f, indent=2)

    make_visualizations(results, model_lookup, X_test, y_test, best_name)

    print(f"\nDone in {time.time() - t0:.1f}s. Models -> {config.MODEL_DIR}, "
          f"figures -> {config.FIG_DIR}")
    return results, model_lookup, best_name


def make_visualizations(results, model_lookup, X_test, y_test, best_name):
    names = list(results.keys())
    aucs = [results[n][0]["roc_auc"] for n in names]
    f1s = [results[n][0]["f1"] for n in names]
    accs = [results[n][0]["accuracy"] for n in names]

    # 1. Before vs after bar chart
    fig, ax = plt.subplots(figsize=(12, 6))
    x = np.arange(len(names))
    width = 0.25
    base_color, ens_color = "#94a3b8", "#2563eb"
    colors = [base_color if "Baseline" in n else ens_color for n in names]
    ax.bar(x - width, accs, width, label="Accuracy", color=colors, alpha=0.55)
    ax.bar(x, aucs, width, label="ROC-AUC", color=colors)
    ax.bar(x + width, f1s, width, label="F1-score", color=colors, alpha=0.8, hatch="//")
    ax.set_xticks(x)
    ax.set_xticklabels(names, rotation=20, ha="right")
    ax.set_ylim(0, 1.05)
    ax.set_title("Before (Untuned Baseline) vs After (Tuned Ensembles) — Held-out Test Set")
    ax.legend()
    for i, v in enumerate(aucs):
        ax.text(i, v + 0.015, f"{v:.3f}", ha="center", fontsize=8)
    plt.tight_layout()
    plt.savefig(f"{config.FIG_DIR}/01_before_after_comparison.png", dpi=150)
    plt.close()

    # 2. ROC curve overlay
    fig, ax = plt.subplots(figsize=(7, 7))
    for n, model in model_lookup.items():
        RocCurveDisplay.from_estimator(model, X_test, y_test, ax=ax, name=n)
    ax.plot([0, 1], [0, 1], linestyle="--", color="gray", label="Chance")
    ax.set_title("ROC Curve Comparison — Baseline vs Ensembles")
    plt.tight_layout()
    plt.savefig(f"{config.FIG_DIR}/02_roc_curves.png", dpi=150)
    plt.close()

    # 3. Confusion matrices grid
    fig, axes = plt.subplots(2, 3, figsize=(15, 9))
    for ax, (n, model) in zip(axes.ravel(), model_lookup.items()):
        y_pred = model.predict(X_test)
        ConfusionMatrixDisplay.from_predictions(
            y_test, y_pred, ax=ax, colorbar=False, cmap="Blues"
        )
        ax.set_title(n, fontsize=10)
    for ax in axes.ravel()[len(model_lookup):]:
        ax.axis("off")
    plt.tight_layout()
    plt.savefig(f"{config.FIG_DIR}/03_confusion_matrices.png", dpi=150)
    plt.close()

    # 4. Full metric heatmap
    metric_names = ["accuracy", "precision", "recall", "f1", "roc_auc", "pr_auc"]
    data = np.array([[results[n][0][m] for m in metric_names] for n in names])
    fig, ax = plt.subplots(figsize=(9, 5))
    im = ax.imshow(data, cmap="Greens", vmin=0.4, vmax=1.0, aspect="auto")
    ax.set_xticks(range(len(metric_names)))
    ax.set_xticklabels(metric_names, rotation=30, ha="right")
    ax.set_yticks(range(len(names)))
    ax.set_yticklabels(names)
    for i in range(len(names)):
        for j in range(len(metric_names)):
            ax.text(j, i, f"{data[i, j]:.3f}", ha="center", va="center", fontsize=9)
    ax.set_title("Full Metric Comparison — All Models on the Same Held-out Test Set")
    plt.colorbar(im, ax=ax, shrink=0.8)
    plt.tight_layout()
    plt.savefig(f"{config.FIG_DIR}/04_metric_heatmap.png", dpi=150)
    plt.close()


if __name__ == "__main__":
    main()
