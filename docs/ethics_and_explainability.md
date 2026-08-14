# Q4 — Model Explainability and Ethics

## Explainability method and why it was chosen
SHAP's `TreeExplainer` is applied to the **Boosting (XGBoost)** model
rather than to the heterogeneous Voting/Stacking ensembles. This is a
deliberate, defensible trade-off:

- `TreeExplainer` computes **exact** Shapley values for tree ensembles in
  polynomial time.
- Explaining a heterogeneous Voting/Stacking ensemble (which mixes a
  linear model with two different tree ensembles) has no exact fast
  method — it would require the much slower, approximate
  `KernelExplainer`, which is impractical for the live, per-prediction
  explanations the dashboard needs.
- XGBoost is consistently a top-2 performer by ROC-AUC across our runs
  (see `outputs/reports/metrics.json`), so its reasoning is a faithful,
  fast stand-in for "why the pipeline flags this patient."

Two levels of explanation are produced (see `outputs/figures/05-07_*.png`
and the dashboard's Explainability tab):

- **Global** — a SHAP beeswarm summary plot and a mean-|SHAP| bar chart
  across the full test set, showing which features drive risk *on
  average*.
- **Local** — SHAP waterfall plots for two individual test-set patients
  (the highest-predicted-risk case and a borderline ~50/50 case), plus a
  live waterfall generated on demand in the dashboard for any patient a
  user enters.

## Influential features, in domain language
`Glucose_BMI_interaction` and raw `Glucose` dominate the global ranking —
consistent with the clinical understanding that elevated blood glucose
combined with high BMI is the strongest joint signal of metabolic risk.
`Insulin` and the engineered insulin-to-glucose ratio (a compensatory
hyperinsulinemia proxy) contribute next, followed by `BMI_Age_interaction`
and `Pregnancies_Age_ratio` (a gestational-diabetes-history proxy). `Age`
and `DiabetesPedigreeFunction` (family-history proxy) matter, but less than
the current metabolic measurements — which matches clinical intuition that
*present* metabolic state outweighs historical/genetic risk factors in a
point-in-time screening tool.

## Bias and fairness
The source cohort (adult women of Pima heritage) is **not representative**
of a general population, and this is the single biggest fairness caveat
of the project. A model whose top features are glucose and BMI is
biologically well-motivated, but a model *trained* on one demographic can
silently under- or over-predict risk when applied to a different one
(different baseline BMI distributions, different age-of-onset patterns,
etc.). Before any real deployment this pipeline would need **re-validation
on the target clinic's actual patient population**, ideally with a
fairness audit stratified by age group and any other demographic variable
available in that population.

## Privacy
No personally identifiable information is used, only de-identified
clinical measurements. The dashboard's "live retrain" feature persists
only the same 8 measurements plus outcome to a local CSV
(`data/live_feedback.csv`) — in a real deployment this would require a
proper consent and data-governance process before persisting *any*
patient-level data, even de-identified, and the current implementation
should be read as a demonstration of the continual-learning workflow, not
a compliant clinical data pipeline.

## Uncertainty
With 768 base records, this model's confidence intervals are wide relative
to a large-scale clinical study. The dashboard exposes a **probability**
rather than only a label for exactly this reason — a clinician can and
should weigh a 52% score very differently from a 91% score, and collapsing
both to the same binary flag would discard information that matters most
in the ambiguous middle of the range.

## Cost of false positives vs. false negatives
- **False negative** (model says low risk, patient is actually at risk):
  a missed early-intervention opportunity. This is the **costlier** error
  in a screening context, since it delays care until symptoms force a
  visit.
- **False positive** (model says high risk, patient is not): an
  unnecessary confirmatory lab test — an inconvenience and a use of scarce
  clinic resources, but comparatively low clinical harm.

Because false negatives are costlier here, ensemble selection is optimized
on **ROC-AUC** (which weighs both error types across all thresholds, so it
doesn't hard-code an asymmetry we haven't justified with real cost data),
and **recall** is reported prominently alongside accuracy rather than
accuracy alone. The best ensemble's recall is ~77% on the held-out test
set — i.e. it correctly flags roughly 3 in 4 truly at-risk patients. A real
deployment, once real cost data on missed-vs-unnecessary-referrals is
available, could deliberately shift the decision threshold to trade some
precision for even higher recall.

## Human oversight
This tool is designed to sit **upstream of a clinician**, never in place
of one. Every prediction should route to a confirmatory lab test and
clinical judgement — the model narrows *who* gets tested sooner; it never
finalizes a diagnosis, and the dashboard's own copy states this
explicitly next to every prediction.

## Limits on deployment
- **Not validated outside the source population** — do not deploy as-is to
  a new demographic without local re-validation and a fairness audit.
- **Trained on 768 records** — small by clinical-ML standards; this is a
  proof of concept demonstrating a responsible ML pipeline, not a
  production-grade clinical model.
- **The "live retrain" feature is a demonstration** of a continual-learning
  workflow (refit on the newest available data), not a substitute for
  periodic, properly governed model revalidation with a clinical/ethics
  review board in any real deployment.
