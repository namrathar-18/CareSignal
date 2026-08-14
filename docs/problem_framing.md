# Q1 — Real-World Impact Framing

## Mission selected: **Health**
> "Predict early risk of non-communicable diseases ... in under-resourced clinics."

## The problem
Type-2 diabetes is one of the most common non-communicable diseases (NCDs)
worldwide, and a large share of its downstream cost — amputations,
cardiovascular events, kidney failure — is preventable *if* at-risk
individuals are identified and referred for confirmatory testing and
lifestyle intervention early. The bottleneck in under-resourced clinics is
rarely willingness to treat; it is **triage capacity**: a community health
worker with a blood-pressure cuff, a scale, and a single glucose strip has
no fast way to decide who most urgently needs the clinic's scarce
diagnostic-lab time.

## Intended beneficiaries
- **Frontline / community health workers** — get a fast, low-cost triage
  signal computable from measurements they can already take at a routine
  visit (no lab panel required).
- **Patients** — flagged for confirmatory testing and lifestyle counselling
  *before* symptoms progress, rather than after a complication forces a
  hospital visit.
- **Clinic administrators** — can route scarce diagnostic-testing and
  follow-up capacity toward the patients most likely to need it first.

## Prediction target
Binary classification on the field **`Outcome`**: 1 if the patient's
diagnostic criteria for diabetes are met, 0 otherwise. The deployed system
surfaces a **calibrated risk probability** (e.g. "72% risk"), not just a
label — this lets a clinic set its own triage threshold (e.g. "refer within
a week" above 60%, "routine follow-up" below 35%) rather than being locked
into a single binary cutoff chosen by the model.

## Why machine learning is a suitable approach
Diabetes risk is driven by several measurements that interact
non-additively — elevated glucose matters more in combination with high
BMI than either alone; insulin relative to glucose is a compensatory signal
distinct from either raw value. A simple linear scorecard (the kind
traditionally used in low-resource triage, e.g. FINDRISC-style point
scores) can't easily represent these interactions. Tree-based ensembles
(Random Forest, XGBoost) model these interactions directly while still
allowing per-feature, per-patient explanations via SHAP (Q4) — so the
gain in predictive power doesn't cost the clinician interpretability, which
is the actual reason ML is defensible here rather than just "more
accurate."

## Dataset source and unit of analysis
- **Source:** Pima Indians Diabetes Database, originally collected by the
  National Institute of Diabetes and Digestive and Kidney Diseases (NIDDK),
  a U.S. National Institutes of Health institute. Accessed via the public
  mirror
  [`raw.githubusercontent.com/plotly/datasets/master/diabetes.csv`](https://raw.githubusercontent.com/plotly/datasets/master/diabetes.csv).
- **Unit of analysis:** one row = one adult female patient (age 21+, of
  Pima Indian heritage) with 8 clinical measurements (pregnancies, plasma
  glucose, blood pressure, skin-fold thickness, serum insulin, BMI,
  diabetes-pedigree function, age) and a binary diabetes outcome.
- **Size:** 768 records, 35% positive class.
- No personally identifiable information is present or required; all
  fields are de-identified clinical measurements.

## Responsible-use limitations (stated up front)
1. **Population specificity.** The source cohort is a single demographic
   (adult women of Pima heritage). Predictions should not be assumed to
   generalize to other populations without local re-validation — this
   project is a proof-of-concept pipeline, not a validated clinical
   product.
2. **Screening aid, never a diagnosis.** A positive flag means *"refer for
   confirmatory lab testing,"* never *"this patient has diabetes."* See
   `docs/ethics_and_explainability.md` for the full discussion of human
   oversight and deployment limits.
3. **Small-sample caveat.** 768 records is small by modern ML standards.
   The pipeline uses stratified train/validation/test splits and
   cross-validation specifically to keep reported metrics honest at this
   scale, but individual-prediction confidence intervals are necessarily
   wider than a large-scale clinical model would have.
