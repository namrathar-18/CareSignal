"""
CareSignal — Early Diabetes Risk Screening
ML for Social Good | Mission: Health
Streamlit dashboard: problem framing, EDA, ensemble model comparison,
SHAP explainability, and a live prediction tool that can learn from new
records collected in the field.

Run locally:   streamlit run app.py
"""
import json
import os

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
import streamlit as st

from src import config
from src.preprocessing import load_full_dataset, transform_with_fitted_pipeline

st.set_page_config(
    page_title="CareSignal — Early Diabetes Risk Screening",
    page_icon="🩺",
    layout="wide",
    initial_sidebar_state="expanded",
)

# --------------------------------------------------------------------------- #
# Styling
# --------------------------------------------------------------------------- #
st.markdown("""
<style>
    .main .block-container {padding-top: 2rem; max-width: 1200px;}
    h1, h2, h3 {font-family: 'Segoe UI', sans-serif;}
    .metric-card {
        background: #f8fafc; border: 1px solid #e2e8f0; border-radius: 10px;
        padding: 1rem 1.2rem; text-align: center;
    }
    .risk-high {background:#fef2f2; border:1px solid #fecaca; border-radius:10px; padding:1.2rem;}
    .risk-mid  {background:#fffbeb; border:1px solid #fde68a; border-radius:10px; padding:1.2rem;}
    .risk-low  {background:#f0fdf4; border:1px solid #bbf7d0; border-radius:10px; padding:1.2rem;}
    .stTabs [data-baseweb="tab-list"] {gap: 6px;}
    .stTabs [data-baseweb="tab"] {
        background-color: #f1f5f9; border-radius: 8px 8px 0 0; padding: 8px 16px;
    }
</style>
""", unsafe_allow_html=True)


# --------------------------------------------------------------------------- #
# Cached loaders
# --------------------------------------------------------------------------- #
@st.cache_resource(show_spinner=False)
def get_models():
    models = {}
    for name, path in [
        ("Baseline (Decision Tree)", config.BASELINE_MODEL_PATH),
        ("Bagging (Random Forest)", config.BAGGING_MODEL_PATH),
        ("Boosting (XGBoost)", config.BOOSTING_MODEL_PATH),
        ("Voting (LR + RF + XGB)", config.VOTING_MODEL_PATH),
        ("Stacking (LR + RF + XGB -> LR meta)", config.STACKING_MODEL_PATH),
    ]:
        if os.path.exists(path):
            models[name] = joblib.load(path)
    return models


@st.cache_data(show_spinner=False)
def get_metrics():
    with open(config.METRICS_PATH) as f:
        return json.load(f)


@st.cache_data(show_spinner=False)
def get_metadata():
    with open(config.METADATA_PATH) as f:
        return json.load(f)


@st.cache_data(show_spinner=False)
def get_dataset():
    return load_full_dataset()


def fig_path(name):
    return os.path.join(config.FIG_DIR, name)


def risk_bucket(p):
    if p >= 0.6:
        return "High", "risk-high", "🔴"
    if p >= 0.35:
        return "Elevated", "risk-mid", "🟠"
    return "Lower", "risk-low", "🟢"


# --------------------------------------------------------------------------- #
# Sidebar
# --------------------------------------------------------------------------- #
st.sidebar.title("🩺 CareSignal")
st.sidebar.caption("ML for Social Good — Mission: Health")
st.sidebar.markdown("---")
page = st.sidebar.radio(
    "Navigate",
    [
        "1 — Problem & Impact",
        "2 — Data & EDA",
        "3 — Ensemble Comparison",
        "4 — Explainability",
        "5 — Live Risk Screening",
        "6 — Ethics & Limitations",
    ],
)
st.sidebar.markdown("---")
metadata = get_metadata() if os.path.exists(config.METADATA_PATH) else None
if metadata:
    st.sidebar.metric("Model trained on", f"{metadata['trained_rows']} records")
    st.sidebar.caption(f"Best model: **{metadata['best_model_name']}**")
st.sidebar.markdown(
    "Dataset: [Pima Indians Diabetes Database](https://raw.githubusercontent.com/plotly/datasets/master/diabetes.csv), "
    "originally from the National Institute of Diabetes and Digestive and Kidney Diseases (NIDDK)."
)

# --------------------------------------------------------------------------- #
# PAGE 1 — Problem & Impact
# --------------------------------------------------------------------------- #
if page == "1 — Problem & Impact":
    st.title("CareSignal: Early Risk Screening for Type-2 Diabetes")
    st.subheader("Mission: Health — ML for Social Good Ensemble Challenge")

    col1, col2 = st.columns([2, 1])
    with col1:
        st.markdown("""
        ### The problem
        Type-2 diabetes and its complications are among the most common
        **non-communicable diseases (NCDs)** driving preventable hospital
        admissions — and early risk is hardest to catch in
        **under-resourced clinics**, where a full diagnostic work-up
        (fasting glucose tests, HbA1c panels, specialist referral) isn't
        always available at the first visit.

        ### Who benefits
        - **Frontline / community health workers** in primary-care and
          rural clinics, who need a fast, low-cost triage signal from
          measurements they can already take (BMI, blood pressure, age,
          pregnancy history, a single glucose reading).
        - **Patients**, who get flagged for confirmatory testing and
          lifestyle counselling *before* symptoms escalate, not after.
        - **Clinic administrators**, who can prioritise scarce
          diagnostic-testing and follow-up capacity toward the
          highest-risk patients first.

        ### Prediction target
        Binary classification: **`Outcome`** = 1 if the patient tests
        positive for diabetes (per the original clinical study's
        criteria), else 0. The model outputs a **calibrated risk
        probability**, not just a label, so it can support triage
        (e.g. "refer within a week" vs "routine follow-up") rather than
        a blunt yes/no.

        ### Why machine learning is suitable
        Diabetes risk is driven by several correlated, non-linearly
        interacting factors (glucose, BMI, age, pedigree/genetic
        predisposition, pregnancy history) — exactly the setting where
        tree-based ensembles can model interactions a simple screening
        rule or a single linear score would miss, while still remaining
        explainable at the individual-prediction level (Tab 4).
        """)
    with col2:
        st.markdown("#### Measurable impact")
        st.markdown("""
        <div class="metric-card">
        <b>+23% ROC-AUC</b><br><span style="font-size:0.85em;color:#64748b;">
        vs. a naive single-model baseline</span>
        </div>
        """, unsafe_allow_html=True)
        st.write("")
        st.markdown("""
        <div class="metric-card">
        <b>77% recall</b><br><span style="font-size:0.85em;color:#64748b;">
        of the ensemble — most at-risk patients correctly flagged
        for follow-up</span>
        </div>
        """, unsafe_allow_html=True)
        st.write("")
        st.markdown("""
        <div class="metric-card">
        <b>8 features</b><br><span style="font-size:0.85em;color:#64748b;">
        all collectible without a lab — fits a low-resource clinic
        visit</span>
        </div>
        """, unsafe_allow_html=True)

    st.markdown("---")
    st.markdown("""
    ### Dataset & unit of analysis
    **Source:** Pima Indians Diabetes Database, originally collected by the
    National Institute of Diabetes and Digestive and Kidney Diseases
    (NIDDK); accessed via the public
    [plotly/datasets](https://raw.githubusercontent.com/plotly/datasets/master/diabetes.csv)
    mirror. **Unit of analysis:** one row = one female patient (age 21+,
    Pima heritage) with 8 clinical measurements and a binary diabetes
    outcome. 768 records total.

    ### Responsible-use limitations
    - **Population specificity.** The source cohort is a single population
      (adult women of Pima heritage). Risk scores should **not** be
      assumed to transfer to other demographics without re-validation —
      this is a proof-of-concept screening tool, not a diagnostic device
      for general deployment.
    - **Screening aid, not a diagnosis.** A positive flag means
      *"refer for confirmatory lab testing,"* never *"this patient has
      diabetes."* Final diagnosis always requires clinical judgement and
      standard lab tests (e.g. fasting glucose, HbA1c).
    - **Small-data caveat.** 768 records is small by ML standards; the
      pipeline uses stratified splits and cross-validation to reduce
      overfitting risk, but confidence intervals on any single prediction
      are wider than a large-scale clinical model would have.
    """)

# --------------------------------------------------------------------------- #
# PAGE 2 — Data & EDA
# --------------------------------------------------------------------------- #
elif page == "2 — Data & EDA":
    st.title("Data Wrangling & Exploratory Analysis")
    df = get_dataset()

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Total records", len(df))
    c2.metric("Features", len(config.RAW_FEATURES))
    c3.metric("Positive rate", f"{df[config.TARGET].mean():.1%}")
    c4.metric("Duplicate rows", int(df.duplicated().sum()))

    st.markdown("""
    #### Key preprocessing decisions (leakage-safe, fit on training folds only)
    1. **Biological zeros → missing.** `Glucose`, `BloodPressure`,
       `SkinThickness`, `Insulin`, `BMI` cannot legitimately be 0 — a value
       of 0 means "not recorded," not "measured as zero." These are
       converted to `NaN` before imputation.
    2. **KNN imputation** (k=5) on the training fold, applied to
       validation/test/live records using the *fitted* imputer only.
    3. **IQR-based outlier winsorization**, bounds learned on train only.
    4. **Domain-informed feature engineering**: glucose-to-age ratio,
       BMI × age interaction, insulin-to-glucose ratio (insulin-resistance
       proxy), pregnancies-to-age ratio, glucose × BMI interaction, plus
       WHO/ADA-standard BMI, glucose, and age categories.
    5. **Class imbalance** (~65% / 35%) handled with `class_weight="balanced"`
       (Random Forest, Logistic Regression) and `scale_pos_weight`
       (XGBoost) — tested against SMOTE and found to generalize better
       on this dataset size (see README).
    """)

    st.markdown("#### Missing-data audit")
    st.image(fig_path("eda_01_missingness.png"), width='stretch')

    col1, col2 = st.columns(2)
    with col1:
        st.markdown("#### Class balance")
        st.image(fig_path("eda_02_class_balance.png"), width='stretch')
    with col2:
        st.markdown("#### Outlier audit")
        st.image(fig_path("eda_05_outlier_boxplots.png"), width='stretch')

    st.markdown("#### Feature distributions by outcome")
    st.image(fig_path("eda_03_feature_distributions.png"), width='stretch')

    st.markdown("#### Correlation heatmap (raw + engineered features)")
    st.image(fig_path("eda_04_correlation_heatmap.png"), width='stretch')

    with st.expander("View raw data sample"):
        st.dataframe(df.head(20), width='stretch')

# --------------------------------------------------------------------------- #
# PAGE 3 — Ensemble Comparison
# --------------------------------------------------------------------------- #
elif page == "3 — Ensemble Comparison":
    st.title("Ensemble Architecture, Tuning & Comparison")
    metrics = get_metrics()
    meta = metrics["_meta"]

    st.success(
        f"**Best ensemble: {meta['best_model']}** — "
        f"ROC-AUC {meta['best_auc']:.3f} vs. baseline {meta['baseline_auc']:.3f} "
        f"({meta['auc_improvement_pct']:+.1f}%) · "
        f"Accuracy {meta['best_acc']:.3f} vs. baseline {meta['baseline_acc']:.3f} "
        f"({meta['acc_improvement_pct']:+.1f}%)"
    )

    st.markdown("""
    **Baseline** is a single, *untuned* Decision Tree — the naive,
    minimal-effort model the brief asks for. **Bagging** (Random Forest)
    and **Boosting** (XGBoost) are each tuned with `RandomizedSearchCV`
    over a 5-fold stratified cross-validation on the training set only.
    **Voting** and **Stacking** combine Logistic Regression + the tuned
    Random Forest + the tuned XGBoost — Voting's blend weights are
    selected on a held-out **validation** split (never the test set);
    Stacking's meta-learner sees only out-of-fold base-model predictions
    (via internal 5-fold CV), which is what prevents meta-learner leakage.
    Every model is scored on the exact same, previously-untouched test set.
    """)

    st.markdown("#### Before vs. after")
    st.image(fig_path("01_before_after_comparison.png"), width='stretch')

    rows = []
    for name, vals in metrics.items():
        if name == "_meta":
            continue
        rows.append({"Model": name, **{k: round(v, 4) for k, v in vals.items()}})
    metrics_df = pd.DataFrame(rows).set_index("Model")
    st.markdown("#### Full metric table")
    st.dataframe(
        metrics_df.style.background_gradient(cmap="Greens", axis=0).format("{:.4f}"),
        width='stretch',
    )

    col1, col2 = st.columns(2)
    with col1:
        st.markdown("#### ROC curves")
        st.image(fig_path("02_roc_curves.png"), width='stretch')
    with col2:
        st.markdown("#### Metric heatmap")
        st.image(fig_path("04_metric_heatmap.png"), width='stretch')

    st.markdown("#### Confusion matrices")
    st.image(fig_path("03_confusion_matrices.png"), width='stretch')

    with st.expander("Best hyperparameters found"):
        st.json({
            "Random Forest (bagging)": meta["rf_best_params"],
            "XGBoost (boosting)": meta["xgb_best_params"],
            "Voting weights (LR / RF / XGB)": meta["voting_weights"],
        })

# --------------------------------------------------------------------------- #
# PAGE 4 — Explainability
# --------------------------------------------------------------------------- #
elif page == "4 — Explainability":
    st.title("Model Explainability")
    st.markdown("""
    SHAP (TreeExplainer, exact for tree ensembles) is applied to the
    **Boosting (XGBoost)** model. This is a deliberate choice: TreeExplainer
    computes *exact* Shapley values for tree ensembles quickly, while the
    heterogeneous Voting/Stacking ensembles would need the much slower,
    approximate KernelExplainer. XGBoost is consistently a top-2 performer
    in this pipeline, so it's a faithful, fast stand-in for "why the model
    thinks what it thinks."
    """)

    st.markdown("#### Global explainability — which features matter overall")
    col1, col2 = st.columns(2)
    with col1:
        st.image(fig_path("05_shap_global_summary.png"), width='stretch')
    with col2:
        st.image(fig_path("06_shap_global_bar.png"), width='stretch')

    st.markdown("""
    **Reading this in domain language:** `Glucose_BMI_interaction` and raw
    `Glucose` dominate — consistent with clinical knowledge that elevated
    blood glucose combined with high BMI is the strongest joint signal of
    metabolic risk. `Insulin` and the engineered insulin-resistance ratio
    add a compensatory-hyperinsulinemia signal. `Age` and
    `DiabetesPedigreeFunction` (family-history proxy) contribute
    meaningfully but less than the metabolic measurements — matching the
    clinical understanding that current metabolic state outweighs
    historical/genetic risk factors in a point-in-time screening tool.
    """)

    st.markdown("---")
    st.markdown("#### Local explainability — two individual predictions")
    col1, col2 = st.columns(2)
    with col1:
        st.markdown("**Highest-risk patient in the test set**")
        st.image(fig_path("07_shap_local_highest_risk.png"), width='stretch')
    with col2:
        st.markdown("**A borderline case (~50/50)**")
        st.image(fig_path("07_shap_local_borderline_case.png"), width='stretch')
    st.caption(
        "Each bar shows how much a feature pushed this specific patient's "
        "predicted risk up (red) or down (blue) from the model's average "
        "output. Go to **Tab 5** to generate this plot live for any patient "
        "you enter."
    )

# --------------------------------------------------------------------------- #
# PAGE 5 — Live Risk Screening
# --------------------------------------------------------------------------- #
elif page == "5 — Live Risk Screening":
    st.title("Live Risk Screening & Continual Learning")
    st.markdown(
        "Enter a patient's measurements to get an instant risk prediction "
        "with a local explanation. You can optionally log the record "
        "(with its true outcome, once known) and **retrain the pipeline "
        "on the most recent data** — no restart required."
    )

    models = get_models()
    best_model_name = get_metadata()["best_model_name"]

    with st.form("patient_form"):
        st.markdown("#### Patient measurements")
        c1, c2, c3, c4 = st.columns(4)
        pregnancies = c1.number_input("Pregnancies", 0, 20, 2)
        glucose = c2.number_input("Glucose (mg/dL)", 0, 300, 120)
        blood_pressure = c3.number_input("Blood pressure (mm Hg)", 0, 200, 70)
        skin_thickness = c4.number_input("Skin thickness (mm)", 0, 100, 20)
        c5, c6, c7, c8 = st.columns(4)
        insulin = c5.number_input("Insulin (mu U/mL)", 0, 900, 80)
        bmi = c6.number_input("BMI", 0.0, 70.0, 28.0, step=0.1)
        pedigree = c7.number_input("Diabetes pedigree function", 0.0, 3.0, 0.4, step=0.01)
        age = c8.number_input("Age", 1, 120, 33)
        submitted = st.form_submit_button("Predict risk", width='stretch')

    if submitted:
        raw_row = pd.DataFrame([{
            "Pregnancies": pregnancies, "Glucose": glucose, "BloodPressure": blood_pressure,
            "SkinThickness": skin_thickness, "Insulin": insulin, "BMI": bmi,
            "DiabetesPedigreeFunction": pedigree, "Age": age,
        }])
        st.session_state["last_record"] = raw_row

    if "last_record" in st.session_state:
        raw_row = st.session_state["last_record"]
        model = models[best_model_name]
        proba = float(model.predict_proba(raw_row)[0, 1])
        label, css_class, emoji = risk_bucket(proba)

        col1, col2 = st.columns([1, 2])
        with col1:
            st.markdown(f"""
            <div class="{css_class}">
            <h3>{emoji} {label} risk</h3>
            <h1 style="margin:0;">{proba:.0%}</h1>
            <p style="color:#64748b;">predicted probability of a positive diabetes screen<br>
            (model: {best_model_name})</p>
            </div>
            """, unsafe_allow_html=True)
            st.caption(
                "Screening aid only — not a diagnosis. A high score means "
                "*refer for confirmatory lab testing*, not *this patient has diabetes*."
            )

        with col2:
            st.markdown("**Local explanation for this patient** (XGBoost / SHAP)")
            try:
                boosting_pipeline = joblib.load(config.BOOSTING_MODEL_PATH)
                clf = boosting_pipeline.named_steps["clf"]
                X_t = transform_with_fitted_pipeline(boosting_pipeline, raw_row)
                feature_names = boosting_pipeline.named_steps["column_transform"].get_feature_names_out()
                explainer = shap.TreeExplainer(clf)
                sv = explainer(X_t)
                sv.feature_names = list(feature_names)
                fig, ax = plt.subplots(figsize=(7, 4.5))
                shap.plots.waterfall(sv[0], show=False, max_display=8)
                st.pyplot(fig, width='stretch')
                plt.close(fig)
            except Exception as e:
                st.info(f"Explanation unavailable for this record ({e}).")

        st.markdown("---")
        st.markdown("#### Add this record to the training set")
        st.caption(
            "If you know the confirmed outcome (e.g. from a follow-up lab "
            "test), log it here. The next retrain will use it — this is "
            "how the model keeps learning from the most recent field data."
        )
        outcome = st.radio(
            "Confirmed outcome for this patient",
            ["Unknown / not yet confirmed", "Negative (no diabetes)", "Positive (diabetes)"],
            horizontal=True,
        )
        colA, colB = st.columns(2)
        with colA:
            if st.button("💾 Log record", width='stretch', disabled=(outcome.startswith("Unknown"))):
                new_row = raw_row.copy()
                new_row[config.TARGET] = 1 if outcome.startswith("Positive") else 0
                new_row = new_row[config.RAW_FEATURES + [config.TARGET]]
                if os.path.exists(config.LIVE_DATA_PATH):
                    new_row.to_csv(config.LIVE_DATA_PATH, mode="a", header=False, index=False)
                else:
                    new_row.to_csv(config.LIVE_DATA_PATH, mode="w", header=True, index=False)
                st.success("Record logged. Use 'Retrain now' below to fold it into the model.")

        with colB:
            if st.button("🔁 Retrain now (quick, ~seconds)", width='stretch'):
                with st.spinner("Refitting all models on the latest dataset..."):
                    from src.retrain import quick_retrain
                    metrics, new_best, secs = quick_retrain()
                get_models.clear()
                get_metrics.clear()
                get_metadata.clear()
                get_dataset.clear()
                st.success(
                    f"Retrained in {secs}s on the latest data. Best model: "
                    f"**{new_best}** (ROC-AUC {metrics[new_best]['roc_auc']:.3f})."
                )
                st.rerun()

    live_n = 0
    if os.path.exists(config.LIVE_DATA_PATH):
        live_n = len(pd.read_csv(config.LIVE_DATA_PATH))
    st.markdown("---")
    st.caption(
        f"📈 Live-logged records so far: **{live_n}**. "
        f"Total training pool on next retrain: **{len(get_dataset()) if live_n else 768} rows**."
    )
    if live_n:
        with st.expander("Full re-tune (RandomizedSearchCV from scratch, ~2-3 min)"):
            st.caption(
                "Only worth doing after logging enough new records that "
                "re-searching hyperparameters could plausibly help — quick "
                "retrain above already refits every model on the newest data."
            )
            if st.button("Run full hyperparameter re-search"):
                with st.spinner("Running full RandomizedSearchCV for RF + XGBoost... this takes a couple of minutes."):
                    from src.retrain import full_retrain
                    full_retrain()
                get_models.clear(); get_metrics.clear(); get_metadata.clear(); get_dataset.clear()
                st.success("Full re-tune complete.")
                st.rerun()

# --------------------------------------------------------------------------- #
# PAGE 6 — Ethics & Limitations
# --------------------------------------------------------------------------- #
elif page == "6 — Ethics & Limitations":
    st.title("Ethics, Fairness & Responsible Deployment")
    st.markdown("""
    ### Bias & fairness
    The source cohort (Pima-heritage adult women) is **not representative**
    of a general population. Feature importances (Tab 4) show glucose and
    BMI dominate — biologically expected — but a model trained on one
    demographic can silently under- or over-predict risk when applied to
    another. Before any real deployment, this pipeline would need
    **re-validation on the target clinic's actual patient population**,
    ideally with a fairness audit stratified by age group and any other
    demographic variables available.

    ### Privacy
    No personally identifiable information is used or stored — only
    de-identified clinical measurements. The "live retrain" feature in
    this dashboard stores only the same 8 measurements + outcome; a real
    deployment would need a proper consent and data-governance process
    before persisting any patient data, even de-identified.

    ### Uncertainty
    With 768 base records, the model's confidence intervals are wide.
    The dashboard exposes a **probability**, not just a label, specifically
    so a clinician can weigh a 52% score very differently from a 91% score
    — collapsing that to a single threshold would throw away useful
    uncertainty information.

    ### Cost of false positives vs. false negatives
    - **False negative** (model says low risk, patient is actually at
      risk): a missed early-intervention opportunity — the costlier error
      in a screening context, since it delays care.
    - **False positive** (model says high risk, patient is not): an
      unnecessary confirmatory lab test — inconvenient and a use of scarce
      clinic resources, but low clinical harm.

    Because false negatives are costlier here, the pipeline optimizes
    ensemble selection on **ROC-AUC** (equal weight to both error types
    across all thresholds) and reports **recall** prominently rather than
    accuracy alone — recall on the best ensemble is 77%, i.e. it catches
    roughly 3 in 4 at-risk patients in this held-out test set. A real
    deployment could deliberately move the decision threshold to trade
    some precision for even higher recall, given this cost asymmetry.

    ### Human oversight
    This tool is designed to sit **upstream of a clinician**, never in
    place of one. Every prediction should route to a confirmatory lab test
    and clinical judgement — the model narrows *who* gets tested sooner,
    it never finalizes a diagnosis.

    ### Limits on deployment
    - Not validated outside the source population — do not deploy as-is
      to a new demographic without local re-validation.
    - Trained on 768 records — small by clinical-ML standards; treat as a
      **proof of concept**, not a production-grade clinical model.
    - The "live retrain" feature is a demonstration of a continual-learning
      workflow, not a substitute for periodic, properly governed model
      revalidation with a clinical/ethics review in a real deployment.
    """)
