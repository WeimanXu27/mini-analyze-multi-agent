from typing import Any, Iterable, List, Optional, Tuple

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    f1_score,
    mean_absolute_error,
    mean_squared_error,
    precision_score,
    r2_score,
    recall_score,
    silhouette_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.svm import SVC, SVR


def is_classification_target(series: pd.Series) -> bool:
    """
    Determine whether a target series should be treated as a classification target.

    Args:
        series: Target column as a pandas Series.

    Returns:
        bool: True if target is categorical/binary, False if it likely represents regression.
    """
    if series.dtype == "object" or series.dtype.name == "category" or series.dtype == "bool":
        return True
    return series.nunique() <= 10


class ModelingError(Exception):
    """Custom exception raised when modeling cannot proceed."""


def prepare_model_inputs(
    df: pd.DataFrame,
    target_col: Optional[str],
    needs_target: bool,
) -> Tuple[pd.DataFrame, Optional[pd.Series]]:
    """
    Prepare encoded features (and optionally target) for modeling.

    Raises:
        ModelingError: when the target is missing or no features remain after encoding.
    """
    df_work = df.copy()

    if needs_target:
        if not target_col or target_col not in df_work.columns:
            raise ModelingError("Please select a valid target column before running this model.")
        y_series = df_work[target_col]
        X_raw = df_work.drop(columns=[target_col])
    else:
        X_raw = (
            df_work.drop(columns=[target_col])
            if target_col and target_col in df_work.columns
            else df_work
        )
        y_series = None

    X_encoded = pd.get_dummies(X_raw, drop_first=True)

    if X_encoded.empty:
        raise ModelingError("No usable features available after encoding. Please adjust your dataset.")

    return X_encoded, y_series


def run_kmeans_model(
    X_encoded: pd.DataFrame,
    n_clusters: int,
) -> Tuple[List[dict], str]:
    """
    Train a K-means clustering model and return structured results.
    """
    if n_clusters < 2:
        raise ModelingError("K-means clustering requires at least 2 clusters.")

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X_encoded)

    kmeans = KMeans(n_clusters=n_clusters, random_state=42, n_init=10)
    labels = kmeans.fit_predict(X_scaled)

    metrics_rows: List[Tuple[str, float]] = [("Inertia", float(kmeans.inertia_))]
    if n_clusters > 1 and len(X_scaled) > n_clusters:
        try:
            score = silhouette_score(X_scaled, labels)
            metrics_rows.append(("Silhouette Score", float(score)))
        except Exception:
            pass

    metrics_df = pd.DataFrame(metrics_rows, columns=["Metric", "Value"])
    cluster_counts = (
        pd.Series(labels)
        .value_counts()
        .sort_index()
        .rename_axis("Cluster")
        .reset_index(name="Count")
    )
    centers_df = pd.DataFrame(kmeans.cluster_centers_, columns=X_encoded.columns)

    sections = [
        ("Key Metrics", metrics_df),
        ("Cluster Counts", cluster_counts),
        ("Cluster Centers (scaled)", centers_df),
    ]

    results = [
        {
            "name": "K-means Clustering",
            "metric_label": metrics_rows[0][0],
            "metric_value": metrics_rows[0][1],
            "sections": sections,
            "extra_message": f"Formed {n_clusters} clusters.",
        }
    ]

    return results, "clustering"


def _infer_problem_type(selected_model: str, y_series: pd.Series) -> str:
    if selected_model == "Linear Regression":
        return "regression"
    if selected_model == "Logistic Regression":
        return "classification"
    return "classification" if is_classification_target(y_series) else "regression"


def _encode_target(problem_type: str, y_series: pd.Series) -> Tuple[np.ndarray, Optional[List[str]]]:
    if problem_type == "classification":
        le = LabelEncoder()
        y_processed = le.fit_transform(y_series)
        if len(np.unique(y_processed)) < 2:
            raise ModelingError("The target column must contain at least two classes for classification.")
        return y_processed, le.classes_.tolist()

    if not np.issubdtype(y_series.dtype, np.number):
        try:
            y_numeric = pd.to_numeric(y_series)
        except Exception as exc:  # pragma: no cover - defensive
            raise ModelingError("The target column must be numeric for regression-based models.") from exc
    else:
        y_numeric = y_series.astype(float)

    return y_numeric.to_numpy(), None


def _classification_summary(
    y_test: np.ndarray,
    preds: np.ndarray,
    class_labels: Optional[List[str]],
) -> Tuple[float, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    acc = accuracy_score(y_test, preds)
    precision = precision_score(y_test, preds, average="weighted", zero_division=0)
    recall = recall_score(y_test, preds, average="weighted", zero_division=0)
    f1 = f1_score(y_test, preds, average="weighted", zero_division=0)

    metrics_df = pd.DataFrame(
        {
            "Metric": ["Accuracy", "Precision", "Recall", "F1"],
            "Value": [acc, precision, recall, f1],
        }
    )

    target_names = [str(c) for c in class_labels] if class_labels else None
    report_dict = classification_report(
        y_test,
        preds,
        target_names=target_names,
        output_dict=True,
        zero_division=0,
    )
    report_df = pd.DataFrame(report_dict).T

    if class_labels:
        y_test_display = pd.Series([class_labels[i] for i in y_test], name="Actual")
        preds_display = pd.Series([class_labels[i] for i in preds], name="Predicted")
    else:
        y_test_display = pd.Series(y_test, name="Actual")
        preds_display = pd.Series(preds, name="Predicted")

    confusion_df = pd.crosstab(y_test_display, preds_display)

    return acc, metrics_df, report_df, confusion_df


def _regression_metrics(y_test: np.ndarray, preds: np.ndarray) -> Tuple[float, pd.DataFrame]:
    mse = mean_squared_error(y_test, preds)
    rmse = np.sqrt(mse)
    mae = mean_absolute_error(y_test, preds)
    r2 = r2_score(y_test, preds)

    metrics_df = pd.DataFrame(
        {
            "Metric": ["MSE", "RMSE", "MAE", "R²"],
            "Value": [mse, rmse, mae, r2],
        }
    )

    return mse, metrics_df


def train_supervised_model(
    selected_model: str,
    X_encoded: pd.DataFrame,
    y_series: pd.Series,
) -> Tuple[str, List[dict]]:
    """
    Train a supervised model and return structured results.
    """
    if y_series is None:
        raise ModelingError("Target column required for supervised models.")

    y_clean = pd.Series(y_series).reset_index(drop=True)
    problem_type = _infer_problem_type(selected_model, y_clean)

    if selected_model == "Linear Regression" and problem_type != "regression":
        raise ModelingError(
            "Linear Regression requires a numeric target. Choose a regression-friendly target or another model."
        )

    if selected_model == "Logistic Regression" and problem_type != "classification":
        raise ModelingError(
            "Logistic Regression requires a categorical target. Choose a classification-friendly target or another model."
        )

    y_processed, class_labels = _encode_target(problem_type, y_clean)

    X_train, X_test, y_train, y_test = train_test_split(
        X_encoded,
        y_processed,
        test_size=0.2,
        random_state=42,
    )

    results: List[dict] = []

    if selected_model == "Linear Regression":
        model = LinearRegression()
        model.fit(X_train, y_train)
        preds = model.predict(X_test)

        mse, metrics_df = _regression_metrics(y_test, preds)
        coef_df = pd.DataFrame(
            {
                "feature": X_train.columns,
                "coefficient": model.coef_,
                "abs_coefficient": np.abs(model.coef_),
            }
        ).sort_values("abs_coefficient", ascending=False)
        coef_df["intercept"] = model.intercept_

        results.append(
            {
                "name": "Linear Regression",
                "metric_label": "MSE",
                "metric_value": float(mse),
                "sections": [
                    ("Key Metrics", metrics_df),
                    ("Coefficients", coef_df),
                ],
            }
        )

    elif selected_model == "Logistic Regression":
        model = LogisticRegression(max_iter=1000)
        model.fit(X_train, y_train)
        preds = model.predict(X_test)

        acc, metrics_df, report_df, confusion_df = _classification_summary(y_test, preds, class_labels)

        coef = model.coef_
        if coef.ndim == 1 or coef.shape[0] == 1:
            coef_values = coef.flatten()
            coef_df = pd.DataFrame(
                {
                    "feature": X_train.columns,
                    "coefficient": coef_values,
                    "abs_coefficient": np.abs(coef_values),
                }
            ).sort_values("abs_coefficient", ascending=False)
        else:
            rows = []
            for idx, coef_row in enumerate(coef):
                label = (
                    str(class_labels[idx])
                    if class_labels and idx < len(class_labels)
                    else f"class_{idx}"
                )
                rows.append(
                    pd.DataFrame(
                        {
                            "class": label,
                            "feature": X_train.columns,
                            "coefficient": coef_row,
                            "abs_coefficient": np.abs(coef_row),
                        }
                    )
                )
            coef_df = (
                pd.concat(rows)
                .sort_values(["class", "abs_coefficient"], ascending=[True, False])
                .reset_index(drop=True)
            )

        results.append(
            {
                "name": "Logistic Regression",
                "metric_label": "Accuracy",
                "metric_value": float(acc),
                "sections": [
                    ("Key Metrics", metrics_df),
                    ("Classification Report", report_df),
                    ("Confusion Matrix", confusion_df),
                    ("Coefficients", coef_df),
                ],
            }
        )

    elif selected_model == "Random Forest":
        if problem_type == "classification":
            model = RandomForestClassifier()
            model.fit(X_train, y_train)
            preds = model.predict(X_test)

            acc, metrics_df, report_df, confusion_df = _classification_summary(y_test, preds, class_labels)

            feature_importance_df = (
                pd.Series(model.feature_importances_, index=X_train.columns, name="importance")
                .sort_values(ascending=False)
                .reset_index()
                .rename(columns={"index": "feature"})
            )

            results.append(
                {
                    "name": "Random Forest (Classifier)",
                    "metric_label": "Accuracy",
                    "metric_value": float(acc),
                    "sections": [
                        ("Key Metrics", metrics_df),
                        ("Classification Report", report_df),
                        ("Confusion Matrix", confusion_df),
                        ("Feature Importances", feature_importance_df),
                    ],
                }
            )
        else:
            model = RandomForestRegressor()
            model.fit(X_train, y_train)
            preds = model.predict(X_test)

            mse, metrics_df = _regression_metrics(y_test, preds)
            feature_importance_df = (
                pd.Series(model.feature_importances_, index=X_train.columns, name="importance")
                .sort_values(ascending=False)
                .reset_index()
                .rename(columns={"index": "feature"})
            )

            results.append(
                {
                    "name": "Random Forest (Regressor)",
                    "metric_label": "MSE",
                    "metric_value": float(mse),
                    "sections": [
                        ("Key Metrics", metrics_df),
                        ("Feature Importances", feature_importance_df),
                    ],
                }
            )

    elif selected_model == "SVM":
        if problem_type == "classification":
            model = Pipeline(
                [
                    ("scaler", StandardScaler()),
                    ("svc", SVC(probability=True)),
                ]
            )
            model.fit(X_train, y_train)
            preds = model.predict(X_test)

            acc, metrics_df, report_df, confusion_df = _classification_summary(y_test, preds, class_labels)

            results.append(
                {
                    "name": "SVM (Classifier)",
                    "metric_label": "Accuracy",
                    "metric_value": float(acc),
                    "sections": [
                        ("Key Metrics", metrics_df),
                        ("Classification Report", report_df),
                        ("Confusion Matrix", confusion_df),
                    ],
                }
            )
        else:
            model = Pipeline(
                [
                    ("scaler", StandardScaler()),
                    ("svr", SVR()),
                ]
            )
            model.fit(X_train, y_train)
            preds = model.predict(X_test)

            mse, metrics_df = _regression_metrics(y_test, preds)
            comparison_df = pd.DataFrame(
                {
                    "Actual": pd.Series(y_test).reset_index(drop=True).head(10),
                    "Predicted": pd.Series(preds).reset_index(drop=True).head(10),
                }
            )

            results.append(
                {
                    "name": "SVM (Regressor)",
                    "metric_label": "MSE",
                    "metric_value": float(mse),
                    "sections": [
                        ("Key Metrics", metrics_df),
                        ("Sample Predictions", comparison_df),
                    ],
                }
            )

    else:
        raise ModelingError(f"Unsupported model selection: {selected_model}")

    return problem_type, results


def recommend_model_from_dataset(
    df: pd.DataFrame,
    target_col: Optional[str],
) -> Tuple[Optional[str], Optional[str]]:
    """
    Recommend a modeling algorithm based on the overall dataset and target column.

    Args:
        df: Full DataFrame currently used for modeling (prepared or original).
        target_col: Name of the target column, or None if not selected.

    Returns:
        (problem_type_hint, recommended_model)
        problem_type_hint in {"classification", "regression", "unsupervised", None}
        recommended_model in {
            "Linear Regression",
            "Logistic Regression",
            "Random Forest",
            "SVM",
            "K-means Clustering",
            None
        }
    """
    # No target → unsupervised case
    if target_col is None or target_col not in df.columns:
        numeric_cols = df.select_dtypes(include="number")
        if numeric_cols.shape[1] >= 2 and len(df) >= 20:
            return "unsupervised", "K-means Clustering"
        return "unsupervised", None

    target = df[target_col]
    n_rows = len(df)
    n_features = df.drop(columns=[target_col]).shape[1]

    # Decide problem type: classification vs regression
    is_numeric = pd.api.types.is_numeric_dtype(target)
    n_unique = target.nunique(dropna=True)

    if (not is_numeric) or (is_numeric and n_unique <= 10):
        problem_type = "classification"
    else:
        problem_type = "regression"

    # -----------------------------
    # Classification recommendations
    # -----------------------------
    if problem_type == "classification":
        # Small sample & low dimension → Logistic Regression (simple & interpretable)
        if n_rows < 500 and n_features <= 15:
            return problem_type, "Logistic Regression"

        # Very high-dimensional feature space → SVM
        if n_features > 30:
            return problem_type, "SVM"

        # Default robust choice → Random Forest
        return problem_type, "Random Forest"

    # -------------------------
    # Regression recommendations
    # -------------------------
    if problem_type == "regression":
        # Small sample & low dimension → Linear Regression
        if n_rows < 500 and n_features <= 10:
            return problem_type, "Linear Regression"

        # Try to detect "almost linear": high correlation with some features
        try:
            corr = df.corr(numeric_only=True)
            if target_col in corr.columns:
                target_corr = corr[target_col].drop(labels=[target_col], errors="ignore")
                if not target_corr.empty and target_corr.abs().max() >= 0.7:
                    return problem_type, "Linear Regression"
        except Exception:
            # If correlation fails for any reason, just ignore and move on
            pass

        # Large dataset → Random Forest
        if n_rows >= 1000:
            return problem_type, "Random Forest"

        # Otherwise → SVM regression
        return problem_type, "SVM"

    # Fallback
    return None, None


# ---------------------------------------------------------------------------
# Data preparation helpers
# ---------------------------------------------------------------------------


def ensure_prepared_dataset(
    session_state: dict[str, Any],
    source_df: pd.DataFrame,
    dataset_signature: str,
) -> pd.DataFrame:
    """
    Ensure the prepared dataset stored in session state matches the current source.

    Returns:
        The prepared DataFrame kept in session state.
    """
    if (
        "prepared_dataset" not in session_state
        or session_state.get("prepared_dataset_source") != dataset_signature
    ):
        session_state["prepared_dataset"] = source_df.copy()
        session_state["prepared_dataset_source"] = dataset_signature

    return session_state["prepared_dataset"]


def set_prepared_dataset(session_state: dict[str, Any], df: pd.DataFrame) -> None:
    """
    Store an updated prepared dataset in session state.
    """
    session_state["prepared_dataset"] = df


def dataset_summary_caption(df: pd.DataFrame) -> str:
    """
    Build a compact caption describing the dataset.
    """
    numeric_cols = df.select_dtypes(include="number").shape[1]
    categorical_cols = df.select_dtypes(exclude="number").shape[1]
    return (
        f"Rows: {df.shape[0]:,} | Columns: {df.shape[1]} "
        f"| Numeric: {numeric_cols} | Categorical: {categorical_cols}"
    )


def apply_cleaning_operations(
    df: pd.DataFrame,
    *,
    remove_missing: bool,
    remove_duplicates: bool,
    standardize_names: bool,
) -> pd.DataFrame:
    """
    Apply basic cleaning transformations to a DataFrame.
    """
    cleaned_df = df.copy()

    if remove_missing:
        cleaned_df = cleaned_df.dropna()
    if remove_duplicates:
        cleaned_df = cleaned_df.drop_duplicates()
    if standardize_names:
        cleaned_df.columns = [
            col.strip().lower().replace(" ", "_") for col in cleaned_df.columns
        ]

    return cleaned_df


def perform_one_hot_encoding(
    df: pd.DataFrame,
    columns: Iterable[str],
    *,
    drop_first: bool,
) -> pd.DataFrame:
    """
    Run one-hot encoding for the selected columns.
    """
    if not columns:
        raise ModelingError("Please select at least one categorical column to encode.")

    return pd.get_dummies(
        df,
        columns=list(columns),
        drop_first=drop_first,
        dtype=int,
    )


def drop_columns(df: pd.DataFrame, columns: Iterable[str]) -> pd.DataFrame:
    """
    Drop a collection of columns from the DataFrame.
    """
    if not columns:
        raise ModelingError("Please select at least one column to drop.")

    missing = [col for col in columns if col not in df.columns]
    if missing:
        raise ModelingError(f"Column(s) not found: {', '.join(missing)}")

    return df.drop(columns=list(columns))

def detect_column_type(df: pd.DataFrame, col: str) -> tuple[str, str]:
    """
    Detect whether a column is Measure/Category and Continuous/Discrete/Nominal/Ordinal.
    
    Args:
        df: DataFrame
        col: Column name
        
    Returns:
        tuple: (measure_or_category, continuous_discrete_nominal_ordinal)
    """
    series = df[col]
    dtype = series.dtype
    n_unique = series.nunique()
    n_total = len(series.dropna())
    
    # Check if numeric
    is_numeric = pd.api.types.is_numeric_dtype(series)
    
    if is_numeric:
        # Measure (numeric)
        measure_category = "Measure"
        
        # Check if it's float (typically continuous)
        if pd.api.types.is_float_dtype(series):
            type_detail = "Continuous"
        elif pd.api.types.is_integer_dtype(series):
            # For integers, check if it's discrete (few unique values) or continuous (many unique values)
            unique_ratio = n_unique / n_total if n_total > 0 else 0
            # Threshold: if more than 10% unique values, consider it continuous (like ID numbers)
            # Otherwise, it's discrete (like counts, categories encoded as integers)
            if unique_ratio > 0.1 or n_unique > 20:
                type_detail = "Continuous"
            else:
                type_detail = "Discrete"
        else:
            # Other numeric types default to Continuous
            type_detail = "Continuous"
    else:
        # Category (non-numeric)
        measure_category = "Category"
        
        # Check if it's boolean (treat as nominal)
        if pd.api.types.is_bool_dtype(series):
            type_detail = "Nominal"
        else:
            # Try to detect if it's ordinal
            # Check if values appear to have a natural order
            unique_vals = series.dropna().unique()
            type_detail = "Nominal"  # Default to nominal
            
            # Check if values are numeric strings that could be ordered (like ratings)
            try:
                numeric_vals = [float(str(v)) for v in unique_vals]
                if len(numeric_vals) == len(unique_vals) and len(unique_vals) <= 10:
                    # If all can be converted to numbers and there are few unique values,
                    # they might represent ordinal levels (like 1-5 rating scale)
                    type_detail = "Ordinal"
            except (ValueError, TypeError):
                # Check for common ordinal patterns in string values
                common_ordinal_patterns = [
                    ['low', 'medium', 'high'],
                    ['small', 'medium', 'large'],
                    ['poor', 'fair', 'good', 'excellent'],
                    ['first', 'second', 'third'],
                ]
                
                unique_str = [str(v).lower() for v in unique_vals]
                for pattern in common_ordinal_patterns:
                    if all(p in unique_str for p in pattern):
                        type_detail = "Ordinal"
                        break
    
    return measure_category, type_detail

def data_card(df: pd.DataFrame):
    # Auto-detect column types
    measure_category_list = []
    type_detail_list = []
    
    for col in df.columns:
        measure_category, type_detail = detect_column_type(df, col)
        measure_category_list.append(measure_category)
        type_detail_list.append(type_detail)

    data_card = {
        "Column Name": df.columns.tolist(),
        "Data Type": [str(df[col].dtype) for col in df.columns],
        "Description": [""] * len(df.columns),
        "Measure/Category": measure_category_list,
        "Continuous/Discrete/Nominal/Ordinal": type_detail_list,
    }
    data_card_df = pd.DataFrame(data_card)
    
    return data_card_df


def ensure_data_card(session_state: dict[str, Any], df: pd.DataFrame) -> pd.DataFrame:
    """
    Ensure data_card exists in session_state, create if missing.
    
    This helper function provides a consistent way to access the data_card
    across all pages. If the data_card doesn't exist, it will be auto-generated
    using the data_card() function.
    
    Args:
        session_state: Streamlit session_state dictionary
        df: DataFrame to generate data_card from if it doesn't exist
        
    Returns:
        DataFrame containing the data_card information
    """
    if "data_card" not in session_state:
        session_state["data_card"] = data_card(df)
    return session_state["data_card"]