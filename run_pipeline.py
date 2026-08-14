"""
Runs the entire pipeline end-to-end in the correct order:
  1. EDA figures
  2. Model training (baseline + bagging + boosting + voting + stacking)
  3. SHAP explainability figures

Usage:
    python run_pipeline.py
"""
from src import eda, explain, train

if __name__ == "__main__":
    print("=" * 70)
    print("STEP 1/3 — Exploratory Data Analysis")
    print("=" * 70)
    eda.main()

    print("\n" + "=" * 70)
    print("STEP 2/3 — Training baseline + ensembles (this takes ~3 minutes)")
    print("=" * 70)
    train.main()

    print("\n" + "=" * 70)
    print("STEP 3/3 — SHAP explainability")
    print("=" * 70)
    explain.main()

    print("\nAll done. Launch the dashboard with:  streamlit run app.py")
