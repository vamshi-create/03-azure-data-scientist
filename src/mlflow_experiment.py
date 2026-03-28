"""
MLflow Experiment Tracking Helper
Azure Data Scientist Associate (DP-100) Portfolio
Author: Vamshi Bhongiri

Provides a clean, opinionated wrapper around MLflow for tracking:
  - Hyperparameters
  - Metrics (per epoch and final)
  - Model artifacts
  - Feature importance plots
  - Confusion matrices
  - Dataset metadata
"""

import mlflow
import mlflow.sklearn
import mlflow.pytorch
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import json
import os
from pathlib import Path
from datetime import datetime
from contextlib import contextmanager
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, confusion_matrix, classification_report,
    mean_absolute_error, mean_squared_error, r2_score,
)


# ---------------------------------------------------------------------------
# Experiment Setup
# ---------------------------------------------------------------------------

def setup_experiment(experiment_name: str, tracking_uri: str = None) -> str:
    """
    Configure MLflow tracking and create or get an experiment.

    Args:
        experiment_name: Name of the MLflow experiment.
        tracking_uri: MLflow tracking server URI. Defaults to local ./mlruns.

    Returns:
        Experiment ID.
    """
    if tracking_uri:
        mlflow.set_tracking_uri(tracking_uri)

    mlflow.set_experiment(experiment_name)
    experiment = mlflow.get_experiment_by_name(experiment_name)
    print(f"MLflow experiment: '{experiment_name}' (ID: {experiment.experiment_id})")
    print(f"Tracking URI: {mlflow.get_tracking_uri()}")
    return experiment.experiment_id


# ---------------------------------------------------------------------------
# Context Manager for Clean Run Lifecycle
# ---------------------------------------------------------------------------

@contextmanager
def mlflow_run(run_name: str, tags: dict = None):
    """
    Context manager for a clean MLflow run with automatic error handling.

    Usage:
        with mlflow_run("xgboost-baseline", tags={"model": "xgboost"}) as run:
            mlflow.log_param("n_estimators", 100)
            mlflow.log_metric("accuracy", 0.92)

    Args:
        run_name: Human-readable name for this run.
        tags: Optional dict of string tags.
    """
    default_tags = {
        "author": "Vamshi Bhongiri",
        "certification": "DP-100",
        "started_at": datetime.utcnow().isoformat(),
    }
    if tags:
        default_tags.update(tags)

    with mlflow.start_run(run_name=run_name, tags=default_tags) as run:
        try:
            print(f"\nMLflow run started: {run_name}")
            print(f"  Run ID: {run.info.run_id}")
            yield run
            mlflow.set_tag("run_status", "SUCCESS")
            print(f"  Run completed successfully.")
        except Exception as e:
            mlflow.set_tag("run_status", "FAILED")
            mlflow.set_tag("error", str(e))
            print(f"  Run FAILED: {e}")
            raise


# ---------------------------------------------------------------------------
# Dataset Logging
# ---------------------------------------------------------------------------

def log_dataset_info(df: pd.DataFrame, name: str, target_col: str = None):
    """
    Log dataset metadata to the active MLflow run.

    Args:
        df: Input DataFrame.
        name: Dataset name label (e.g. "train", "test").
        target_col: Optional target column name.
    """
    mlflow.log_param(f"{name}_rows", df.shape[0])
    mlflow.log_param(f"{name}_cols", df.shape[1])

    if target_col and target_col in df.columns:
        class_dist = df[target_col].value_counts(normalize=True).to_dict()
        for cls, pct in class_dist.items():
            mlflow.log_param(f"{name}_class_{cls}_pct", round(pct, 4))

    missing_pct = df.isna().mean().mean()
    mlflow.log_param(f"{name}_missing_pct", round(missing_pct, 4))

    # Log full schema as JSON artifact
    schema = {
        col: str(dtype) for col, dtype in df.dtypes.items()
    }
    schema_path = f"/tmp/{name}_schema.json"
    with open(schema_path, "w") as f:
        json.dump(schema, f, indent=2)
    mlflow.log_artifact(schema_path, artifact_path="dataset_info")
    os.remove(schema_path)


# ---------------------------------------------------------------------------
# Classification Metrics
# ---------------------------------------------------------------------------

def log_classification_metrics(
    y_true,
    y_pred,
    y_prob=None,
    prefix: str = "",
    labels: list = None,
):
    """
    Log a full set of classification metrics to the active MLflow run.

    Args:
        y_true: Ground truth labels.
        y_pred: Predicted labels.
        y_prob: Predicted probabilities (for ROC-AUC).
        prefix: Metric name prefix (e.g. "test_", "val_").
        labels: Optional list of class labels for the confusion matrix.
    """
    p = f"{prefix}" if prefix else ""

    mlflow.log_metric(f"{p}accuracy",  accuracy_score(y_true, y_pred))
    mlflow.log_metric(f"{p}precision", precision_score(y_true, y_pred, average="weighted", zero_division=0))
    mlflow.log_metric(f"{p}recall",    recall_score(y_true, y_pred, average="weighted", zero_division=0))
    mlflow.log_metric(f"{p}f1",        f1_score(y_true, y_pred, average="weighted", zero_division=0))

    if y_prob is not None:
        try:
            if y_prob.ndim == 2 and y_prob.shape[1] == 2:
                auc = roc_auc_score(y_true, y_prob[:, 1])
            else:
                auc = roc_auc_score(y_true, y_prob, multi_class="ovr", average="weighted")
            mlflow.log_metric(f"{p}roc_auc", auc)
        except Exception:
            pass

    # Log confusion matrix as image artifact
    _log_confusion_matrix(y_true, y_pred, prefix=p, labels=labels)

    # Log full classification report as text artifact
    report = classification_report(y_true, y_pred, target_names=[str(l) for l in (labels or [])] or None)
    report_path = f"/tmp/{p}classification_report.txt"
    with open(report_path, "w") as f:
        f.write(report)
    mlflow.log_artifact(report_path, artifact_path="metrics")
    os.remove(report_path)


def _log_confusion_matrix(y_true, y_pred, prefix: str = "", labels: list = None):
    """Log a confusion matrix heatmap as a PNG artifact."""
    cm = confusion_matrix(y_true, y_pred)
    fig, ax = plt.subplots(figsize=(6, 5))
    im = ax.imshow(cm, interpolation="nearest", cmap=plt.cm.Blues)
    plt.colorbar(im, ax=ax)

    tick_marks = np.arange(cm.shape[0])
    tick_labels = [str(l) for l in (labels or tick_marks)]
    ax.set_xticks(tick_marks)
    ax.set_xticklabels(tick_labels, rotation=45, ha="right")
    ax.set_yticks(tick_marks)
    ax.set_yticklabels(tick_labels)

    thresh = cm.max() / 2.0
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(j, i, cm[i, j], ha="center", va="center",
                    color="white" if cm[i, j] > thresh else "black")

    ax.set_ylabel("True Label")
    ax.set_xlabel("Predicted Label")
    ax.set_title(f"{prefix}Confusion Matrix")
    plt.tight_layout()

    path = f"/tmp/{prefix}confusion_matrix.png"
    plt.savefig(path, dpi=120)
    plt.close()
    mlflow.log_artifact(path, artifact_path="plots")
    os.remove(path)


# ---------------------------------------------------------------------------
# Regression Metrics
# ---------------------------------------------------------------------------

def log_regression_metrics(y_true, y_pred, prefix: str = ""):
    """
    Log regression metrics to the active MLflow run.

    Args:
        y_true: Ground truth values.
        y_pred: Predicted values.
        prefix: Metric name prefix.
    """
    p = f"{prefix}" if prefix else ""
    mlflow.log_metric(f"{p}mae",  mean_absolute_error(y_true, y_pred))
    mlflow.log_metric(f"{p}rmse", mean_squared_error(y_true, y_pred, squared=False))
    mlflow.log_metric(f"{p}r2",   r2_score(y_true, y_pred))

    # Residual plot
    residuals = np.array(y_true) - np.array(y_pred)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))

    axes[0].scatter(y_pred, residuals, alpha=0.5, s=10)
    axes[0].axhline(0, color="red", linestyle="--")
    axes[0].set_xlabel("Predicted")
    axes[0].set_ylabel("Residual")
    axes[0].set_title("Residuals vs Predicted")

    axes[1].hist(residuals, bins=40, edgecolor="white")
    axes[1].set_xlabel("Residual")
    axes[1].set_ylabel("Count")
    axes[1].set_title("Residual Distribution")

    plt.tight_layout()
    path = f"/tmp/{p}residuals.png"
    plt.savefig(path, dpi=120)
    plt.close()
    mlflow.log_artifact(path, artifact_path="plots")
    os.remove(path)


# ---------------------------------------------------------------------------
# Feature Importance
# ---------------------------------------------------------------------------

def log_feature_importance(model, feature_names: list, top_n: int = 20):
    """
    Log feature importance as a bar chart artifact.
    Works with sklearn tree-based models (Random Forest, XGBoost, LightGBM).

    Args:
        model: Fitted model with feature_importances_ attribute.
        feature_names: List of feature column names.
        top_n: Number of top features to display.
    """
    if not hasattr(model, "feature_importances_"):
        print("Model does not have feature_importances_ — skipping.")
        return

    importance = pd.Series(model.feature_importances_, index=feature_names)
    importance = importance.nlargest(top_n).sort_values()

    fig, ax = plt.subplots(figsize=(8, max(4, top_n * 0.3)))
    importance.plot(kind="barh", ax=ax)
    ax.set_xlabel("Importance Score")
    ax.set_title(f"Top {top_n} Feature Importances")
    plt.tight_layout()

    path = "/tmp/feature_importance.png"
    plt.savefig(path, dpi=120)
    plt.close()
    mlflow.log_artifact(path, artifact_path="plots")
    os.remove(path)

    # Also log as JSON
    imp_dict = importance.to_dict()
    imp_path = "/tmp/feature_importance.json"
    with open(imp_path, "w") as f:
        json.dump(imp_dict, f, indent=2)
    mlflow.log_artifact(imp_path, artifact_path="metrics")
    os.remove(imp_path)


# ---------------------------------------------------------------------------
# Per-Epoch Logging (for deep learning)
# ---------------------------------------------------------------------------

def log_epoch_metrics(epoch: int, train_loss: float, val_loss: float,
                      train_acc: float = None, val_acc: float = None):
    """
    Log per-epoch training metrics for deep learning models.

    Args:
        epoch: Current epoch number (1-indexed).
        train_loss: Training loss for this epoch.
        val_loss: Validation loss for this epoch.
        train_acc: Training accuracy (optional).
        val_acc: Validation accuracy (optional).
    """
    step = epoch
    mlflow.log_metric("train_loss", train_loss, step=step)
    mlflow.log_metric("val_loss",   val_loss,   step=step)
    if train_acc is not None:
        mlflow.log_metric("train_accuracy", train_acc, step=step)
    if val_acc is not None:
        mlflow.log_metric("val_accuracy", val_acc, step=step)


# ---------------------------------------------------------------------------
# Quick demo
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    from sklearn.datasets import make_classification
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.model_selection import train_test_split

    setup_experiment("dp100-portfolio-demo")

    X, y = make_classification(n_samples=1000, n_features=20, random_state=42)
    feature_names = [f"feature_{i}" for i in range(20)]
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    with mlflow_run("random-forest-demo", tags={"model_type": "random_forest"}):
        params = {"n_estimators": 100, "max_depth": 5, "random_state": 42}
        mlflow.log_params(params)

        model = RandomForestClassifier(**params)
        model.fit(X_train, y_train)

        y_pred = model.predict(X_test)
        y_prob = model.predict_proba(X_test)

        log_classification_metrics(y_test, y_pred, y_prob=y_prob, prefix="test_")
        log_feature_importance(model, feature_names)
        mlflow.sklearn.log_model(model, artifact_path="model")

    print("\nRun complete. Launch MLflow UI with: mlflow ui")
