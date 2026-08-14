"""
Fast retrain path used by the Streamlit dashboard's "Add record & retrain"
button.

Full hyperparameter search (src/train.py) takes ~3 minutes -- far too slow
for an interactive click. Instead this module re-fits every pipeline using
the hyperparameters already found by the full search (stored in
outputs/reports/metrics.json under "_meta"), but on the CURRENT dataset
(original 768 rows + every live-feedback record captured so far). This is
exactly what "keep learning from the most recent data" means in practice:
the architecture and tuning stay fixed, the training data grows.

Re-running the full RandomizedSearchCV from the dashboard is exposed too
(`full_retrain`), for when the person wants to re-tune from scratch after
accumulating enough new data for that to be worthwhile.
"""
import json
import time

import joblib
from imblearn.pipeline import Pipeline as ImbPipeline
from sklearn.ensemble import RandomForestClassifier, StackingClassifier, VotingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from xgboost import XGBClassifier

from src import config
from src.preprocessing import build_preprocess_steps, load_full_dataset


def _pipeline(clf):
    return ImbPipeline(steps=list(build_preprocess_steps()) + [("clf", clf)])


def quick_retrain():
    """Refit all models with already-known-good hyperparameters on the
    latest data. Runs in a couple of seconds. Returns a metrics dict."""
    t0 = time.time()
    with open(config.METRICS_PATH) as f:
        prior_metrics = json.load(f)
    rf_params = {k.replace("clf__", ""): v for k, v in prior_metrics["_meta"]["rf_best_params"].items()}
    xgb_params = {k.replace("clf__", ""): v for k, v in prior_metrics["_meta"]["xgb_best_params"].items()}
    weights = prior_metrics["_meta"]["voting_weights"]

    df = load_full_dataset()
    X, y = df[config.RAW_FEATURES], df[config.TARGET]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=config.RANDOM_STATE
    )
    scale_pos_weight = (y_train == 0).sum() / (y_train == 1).sum()

    baseline = _pipeline(DecisionTreeClassifier(random_state=config.RANDOM_STATE))
    baseline.fit(X_train, y_train)

    bagging = _pipeline(RandomForestClassifier(
        random_state=config.RANDOM_STATE, n_jobs=-1, **rf_params
    ))
    bagging.fit(X_train, y_train)

    boosting = _pipeline(XGBClassifier(
        random_state=config.RANDOM_STATE, eval_metric="logloss",
        scale_pos_weight=scale_pos_weight, n_jobs=-1, **xgb_params
    ))
    boosting.fit(X_train, y_train)

    lr_member = _pipeline(LogisticRegression(
        max_iter=2000, class_weight="balanced", random_state=config.RANDOM_STATE
    ))
    lr_member.fit(X_train, y_train)

    voting = VotingClassifier(
        estimators=[("lr", lr_member), ("rf", bagging), ("xgb", boosting)],
        voting="soft", weights=[weights["lr"], weights["rf"], weights["xgb"]], n_jobs=-1,
    )
    voting.fit(X_train, y_train)

    stacking = StackingClassifier(
        estimators=[("lr", lr_member), ("rf", bagging), ("xgb", boosting)],
        final_estimator=LogisticRegression(
            max_iter=2000, class_weight="balanced", random_state=config.RANDOM_STATE
        ),
        cv=5, n_jobs=-1,
    )
    stacking.fit(X_train, y_train)

    candidates = {
        "Baseline (Decision Tree)": baseline,
        "Bagging (Random Forest)": bagging,
        "Boosting (XGBoost)": boosting,
        "Voting (LR + RF + XGB)": voting,
        "Stacking (LR + RF + XGB -> LR meta)": stacking,
    }
    metrics = {}
    for name, model in candidates.items():
        proba = model.predict_proba(X_test)[:, 1]
        pred = model.predict(X_test)
        metrics[name] = {
            "accuracy": accuracy_score(y_test, pred),
            "f1": f1_score(y_test, pred),
            "roc_auc": roc_auc_score(y_test, proba),
        }

    best_name = max(
        (n for n in metrics if "Baseline" not in n),
        key=lambda n: metrics[n]["roc_auc"],
    )
    joblib.dump(baseline, config.BASELINE_MODEL_PATH)
    joblib.dump(bagging, config.BAGGING_MODEL_PATH)
    joblib.dump(boosting, config.BOOSTING_MODEL_PATH)
    joblib.dump(voting, config.VOTING_MODEL_PATH)
    joblib.dump(stacking, config.STACKING_MODEL_PATH)
    joblib.dump(candidates[best_name], config.BEST_MODEL_PATH)

    with open(config.METADATA_PATH, "w") as f:
        json.dump({
            "best_model_name": best_name,
            "feature_columns": config.RAW_FEATURES,
            "trained_rows": len(df),
        }, f, indent=2)

    metrics["_meta"] = {
        **prior_metrics["_meta"],
        "best_model": best_name,
        "n_train": len(X_train), "n_test": len(X_test),
        "trained_seconds": round(time.time() - t0, 1),
        "retrain_type": "quick (fixed hyperparameters, refreshed data)",
    }
    with open(config.METRICS_PATH, "w") as f:
        json.dump(metrics, f, indent=2, default=str)

    return metrics, best_name, round(time.time() - t0, 1)


def full_retrain():
    """Runs the complete src/train.py pipeline (fresh hyperparameter
    search) on the latest data. Takes a few minutes."""
    from src import train as train_module
    return train_module.main()
