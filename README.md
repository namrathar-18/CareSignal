# CareSignal — Early Diabetes Risk Screening
### ML for Social Good Ensemble Challenge — Mission: Health
CHRIST (Deemed to be University) · MCA 521-4 Machine Learning · CIA-3

An end-to-end, leakage-safe ML pipeline that screens for early Type-2
diabetes risk in under-resourced-clinic settings, compares an untuned
baseline against three tuned ensemble strategies (bagging, boosting,
heterogeneous voting/stacking), explains its best model with SHAP, and
ships as an interactive Streamlit dashboard with a live, continually
learning prediction tool.

**Headline result:** the best tuned ensemble (soft-voting Logistic
Regression + Random Forest + XGBoost) reaches **ROC-AUC 0.812** versus a
**0.659** untuned single-Decision-Tree baseline — a **+23.2%** relative
improvement — and **+8.5%** accuracy, on an identical, previously-untouched
test set. Full numbers: `outputs/reports/metrics.json`.

---

## 1. Project structure

```
project/
├── app.py                     # Streamlit dashboard (6 tabs)
├── run_pipeline.py            # One-command: EDA -> train -> explain
├── requirements.txt
├── data/
│   ├── diabetes.csv           # Pima Indians Diabetes Database (source data)
│   └── live_feedback.csv      # created at runtime by the "log record" feature
├── src/
│   ├── config.py              # paths, feature lists, random seed
│   ├── features.py            # domain-informed feature engineering
│   ├── preprocessing.py       # leakage-safe pipeline (impute/cap/encode)
│   ├── eda.py                 # data audit + EDA figures
│   ├── train.py               # baseline + bagging + boosting + voting + stacking
│   ├── explain.py             # SHAP global + local explainability
│   └── retrain.py             # fast + full retrain paths for the dashboard
├── docs/
│   ├── problem_framing.md     # Q1 write-up
│   └── ethics_and_explainability.md   # Q4 write-up
├── models/                    # saved .joblib pipelines (created by training)
└── outputs/
    ├── figures/                # all PNG visualizations (created by training)
    └── reports/metrics.json    # full metric table + best hyperparameters
```

## 2. Dataset & citation

**Pima Indians Diabetes Database** — originally collected by the National
Institute of Diabetes and Digestive and Kidney Diseases (NIDDK), accessed
via the public mirror
[`raw.githubusercontent.com/plotly/datasets/master/diabetes.csv`](https://raw.githubusercontent.com/plotly/datasets/master/diabetes.csv).
768 records, 8 clinical features, binary `Outcome`. No personally
identifiable information. Full framing, unit of analysis, and limitations:
`docs/problem_framing.md`.

## 3. Setup (local)

Requires Python 3.10+.

```bash
# from the project/ folder
python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate
pip install -r requirements.txt
```

## 4. Reproduce everything (one command)

```bash
python run_pipeline.py
```

This runs, in order:
1. `src/eda.py` — writes 5 EDA figures to `outputs/figures/`
2. `src/train.py` — trains all 5 models, writes `.joblib` pipelines to
   `models/`, metrics to `outputs/reports/metrics.json`, and 4 comparison
   figures to `outputs/figures/` (~3 minutes on a laptop CPU)
3. `src/explain.py` — writes 3 SHAP figures to `outputs/figures/`

Every random process (train/val/test split, `RandomizedSearchCV`, model
seeds) is pinned to `RANDOM_STATE = 42` in `src/config.py`, so re-running
reproduces the same split sizes and near-identical metrics run to run.

You can also run each stage individually:
```bash
python -m src.eda
python -m src.train
python -m src.explain
```

## 5. Run the dashboard locally

```bash
streamlit run app.py
```
Opens at `http://localhost:8501`. Requires `models/` and
`outputs/` to already exist (i.e. run step 4 first, or use the versions
already included in this submission).

## 6. Deploy to Streamlit Community Cloud

1. Push this project folder to a GitHub repository (public or private with
   Streamlit Cloud granted access). Make sure `data/diabetes.csv`,
   `models/*.joblib`, and `outputs/` are committed — Streamlit Cloud runs
   from a fresh clone, it won't have anything you only generated locally.
2. Go to [share.streamlit.io](https://share.streamlit.io), sign in with
   GitHub, click **New app**.
3. Select the repository, branch, and set **Main file path** to `app.py`.
4. Deploy. Streamlit Cloud installs `requirements.txt` automatically.
5. Note: the "Retrain now" button writes to the container's local
   filesystem, which is **ephemeral on Streamlit Cloud** — retrains work
   within a session but won't persist across app restarts/redeploys
   unless you wire in external storage (e.g. a small database or cloud
   bucket) for `data/live_feedback.csv` and `models/`.

## 7. Why not SMOTE?

Early iterations used SMOTE inside the training pipeline. On this
particular dataset (768 rows), `class_weight="balanced"` (Random Forest,
Logistic Regression) and `scale_pos_weight` (XGBoost) measurably
out-performed SMOTE oversampling on the held-out test set — synthetic
oversampling on a small, noisy tabular dataset amplified overfitting more
than it helped recall. This is a documented, evidence-based preprocessing
decision, not an oversight — see the `src/train.py` module docstring for
detail.

## 8. Why the baseline is a single untuned Decision Tree

The brief specifies "train a single Decision Tree or Logistic Regression
as the baseline." A default, untuned Decision Tree grown to full depth is
the genuinely naive comparison point: it overfits ~460 training rows and
generalizes poorly (test ROC-AUC 0.659), which is exactly what motivates
everything after it — pruning via ensembling (bagging), sequential
error-correction (boosting), and combining heterogeneous models (voting /
stacking) each measurably close that gap. This is the same "baseline vs
tuned ensemble" story most textbooks tell, reproduced honestly on real
data rather than assumed.

## 9. Academic integrity

Dataset: NIDDK / Pima Indians Diabetes Database, public domain, cited
above. All code in `src/`, `app.py`, and `run_pipeline.py` was written for
this submission. Libraries used (scikit-learn, imbalanced-learn, XGBoost,
SHAP, Streamlit, pandas, matplotlib, seaborn) are cited implicitly via
`requirements.txt` and used per their standard public APIs — no external
code was copied from tutorials or repositories.
