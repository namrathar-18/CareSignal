"""
Leakage-safe preprocessing pipeline.

Design decisions (documented so they can be justified in the report):
1. Biological zeros (Glucose=0, BMI=0, etc.) are converted to NaN BEFORE
   anything else, because 0 is physiologically impossible for these
   measurements and is actually a missing-data code in this dataset.
2. Imputation, scaling and one-hot encoding are all fit ONLY on the
   training fold via sklearn's Pipeline/ColumnTransformer, so no
   information from validation/test leaks into training statistics.
3. Class imbalance (Outcome: ~65% negative / 35% positive) is handled with
   SMOTE, applied ONLY inside the training fold via an imblearn Pipeline
   (imblearn's Pipeline skips resampling at predict time automatically),
   which prevents synthetic test leakage.
4. Outlier capping uses IQR winsorization on the raw numeric columns,
   fit on train statistics only, applied as a transformer.
"""
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.impute import KNNImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src import config
from src.features import add_engineered_features


class ZeroToNaN(BaseEstimator, TransformerMixin):
    """Converts biologically-impossible zeros to NaN in the specified columns."""

    def __init__(self, cols):
        self.cols = cols

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        X = X.copy()
        for c in self.cols:
            if c in X.columns:
                X[c] = X[c].replace(0, np.nan)
        return X


class IQRCapper(BaseEstimator, TransformerMixin):
    """Winsorizes numeric outliers using IQR bounds learned on the training fold."""

    def __init__(self, cols):
        self.cols = cols
        self.bounds_ = {}

    def fit(self, X, y=None):
        for c in self.cols:
            if c in X.columns:
                q1, q3 = X[c].quantile(0.25), X[c].quantile(0.75)
                iqr = q3 - q1
                self.bounds_[c] = (q1 - 1.5 * iqr, q3 + 1.5 * iqr)
        return self

    def transform(self, X):
        X = X.copy()
        for c, (low, high) in self.bounds_.items():
            if c in X.columns:
                X[c] = X[c].clip(lower=low, upper=high)
        return X


class FeatureEngineer(BaseEstimator, TransformerMixin):
    """Wraps add_engineered_features as a pipeline step."""

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        return add_engineered_features(X)


def build_preprocess_steps():
    """Returns a FLAT list of (name, transformer) steps (not a nested
    Pipeline object) so it can be spliced directly into an imblearn
    Pipeline — imblearn refuses a Pipeline-within-a-Pipeline."""

    numeric_cols = config.RAW_FEATURES + config.ENGINEERED_FEATURES
    categorical_cols = config.CATEGORICAL_FEATURES

    numeric_transformer = Pipeline(steps=[
        ("imputer", KNNImputer(n_neighbors=5)),
        ("scaler", StandardScaler()),
    ])
    categorical_transformer = Pipeline(steps=[
        ("onehot", OneHotEncoder(handle_unknown="ignore")),
    ])

    column_transformer = ColumnTransformer(transformers=[
        ("num", numeric_transformer, numeric_cols),
        ("cat", categorical_transformer, categorical_cols),
    ])

    return [
        ("zero_to_nan", ZeroToNaN(config.ZERO_AS_MISSING_COLS)),
        ("outlier_cap", IQRCapper(config.RAW_FEATURES)),
        ("feature_engineer", FeatureEngineer()),
        ("column_transform", column_transformer),
    ]


def build_preprocess_pipeline():
    """Returns a standalone sklearn Pipeline that takes RAW feature columns
    in and returns a fully numeric, imputed, scaled, encoded matrix out.
    Used by the Streamlit app so live predictions go through the identical
    transformation as training data (no train/serve skew). NOT used inside
    the training ImbPipeline directly (see build_preprocess_steps)."""
    return Pipeline(steps=build_preprocess_steps())


def transform_with_fitted_pipeline(fitted_imb_pipeline, X_raw: pd.DataFrame):
    """Applies the already-fitted preprocessing steps of a trained
    imblearn Pipeline (zero_to_nan -> outlier_cap -> feature_engineer ->
    column_transform) to new raw data, WITHOUT invoking SMOTE or the
    final classifier. Used by explainability (SHAP needs the transformed
    numeric matrix) and by the Streamlit app for a transparent, identical
    train/serve transformation."""
    X = X_raw
    for name in ("zero_to_nan", "outlier_cap", "feature_engineer", "column_transform"):
        X = fitted_imb_pipeline.named_steps[name].transform(X)
    return X


def load_full_dataset() -> pd.DataFrame:
    """Loads the original dataset plus any live-feedback records captured
    from the Streamlit dashboard, so retraining always uses the most
    recent available data (continual-learning requirement)."""
    df = pd.read_csv(config.RAW_DATA_PATH)
    try:
        live = pd.read_csv(config.LIVE_DATA_PATH)
        if len(live):
            df = pd.concat([df, live], ignore_index=True)
    except FileNotFoundError:
        pass
    df = df.drop_duplicates().reset_index(drop=True)
    return df
