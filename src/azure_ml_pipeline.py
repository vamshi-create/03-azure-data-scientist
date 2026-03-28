"""
Azure ML Pipeline Builder
Azure Data Scientist Associate (DP-100) Portfolio
Author: Vamshi Bhongiri

Builds a reusable 3-step Azure ML pipeline:
  Step 1 — Data preparation and feature engineering
  Step 2 — Model training with hyperparameter tuning
  Step 3 — Model evaluation and conditional registration
"""

import mlflow
from azure.ai.ml import MLClient, Input, Output, command
from azure.ai.ml.entities import (
    AmlCompute,
    Environment,
    ManagedOnlineEndpoint,
    ManagedOnlineDeployment,
    Model,
)
from azure.ai.ml.sweep import Choice, Uniform, BayesianSamplingAlgorithm
from azure.ai.ml.dsl import pipeline
from azure.ai.ml.constants import AssetTypes
from azure.identity import DefaultAzureCredential


# ---------------------------------------------------------------------------
# Client Setup
# ---------------------------------------------------------------------------

def get_ml_client(
    subscription_id: str,
    resource_group: str,
    workspace_name: str,
) -> MLClient:
    """
    Create and return an authenticated Azure ML client.

    Args:
        subscription_id: Azure subscription ID.
        resource_group: Resource group containing the workspace.
        workspace_name: Azure ML workspace name.

    Returns:
        Authenticated MLClient.
    """
    return MLClient(
        credential=DefaultAzureCredential(),
        subscription_id=subscription_id,
        resource_group_name=resource_group,
        workspace_name=workspace_name,
    )


# ---------------------------------------------------------------------------
# Compute Cluster
# ---------------------------------------------------------------------------

def get_or_create_compute(ml_client: MLClient, cluster_name: str = "cpu-cluster") -> str:
    """
    Get an existing compute cluster or create one if it doesn't exist.

    Args:
        ml_client: Authenticated MLClient.
        cluster_name: Name of the compute cluster.

    Returns:
        Name of the compute cluster.
    """
    try:
        cluster = ml_client.compute.get(cluster_name)
        print(f"Using existing compute cluster: {cluster_name}")
    except Exception:
        print(f"Creating compute cluster: {cluster_name}")
        cluster = AmlCompute(
            name=cluster_name,
            type="amlcompute",
            size="STANDARD_DS3_v2",
            min_instances=0,
            max_instances=4,
            idle_time_before_scale_down=120,
        )
        ml_client.compute.begin_create_or_update(cluster).result()
        print(f"Compute cluster '{cluster_name}' created.")

    return cluster_name


# ---------------------------------------------------------------------------
# Pipeline Component Definitions
# ---------------------------------------------------------------------------

def make_data_prep_component(environment: str, compute: str) -> command:
    """Return a data preparation pipeline component."""
    return command(
        name="data_prep",
        display_name="Data Preparation & Feature Engineering",
        description="Cleans raw data, engineers features, and splits into train/test sets.",
        inputs={
            "raw_data": Input(type=AssetTypes.URI_FOLDER),
            "test_size": Input(type="number", default=0.2),
            "random_state": Input(type="integer", default=42),
        },
        outputs={
            "train_data": Output(type=AssetTypes.URI_FOLDER),
            "test_data": Output(type=AssetTypes.URI_FOLDER),
        },
        code="./src/steps/data_prep",
        command=(
            "python data_prep.py "
            "--raw_data ${{inputs.raw_data}} "
            "--train_data ${{outputs.train_data}} "
            "--test_data ${{outputs.test_data}} "
            "--test_size ${{inputs.test_size}} "
            "--random_state ${{inputs.random_state}}"
        ),
        environment=environment,
        compute=compute,
    )


def make_train_component(environment: str, compute: str) -> command:
    """Return a model training pipeline component."""
    return command(
        name="model_train",
        display_name="Model Training with MLflow Tracking",
        description="Trains a classification model and logs metrics and the model artifact to MLflow.",
        inputs={
            "train_data": Input(type=AssetTypes.URI_FOLDER),
            "n_estimators": Input(type="integer", default=100),
            "max_depth": Input(type="integer", default=5),
            "learning_rate": Input(type="number", default=0.1),
            "experiment_name": Input(type="string", default="portfolio-experiment"),
        },
        outputs={
            "model_output": Output(type=AssetTypes.MLFLOW_MODEL),
        },
        code="./src/steps/train",
        command=(
            "python train.py "
            "--train_data ${{inputs.train_data}} "
            "--model_output ${{outputs.model_output}} "
            "--n_estimators ${{inputs.n_estimators}} "
            "--max_depth ${{inputs.max_depth}} "
            "--learning_rate ${{inputs.learning_rate}} "
            "--experiment_name ${{inputs.experiment_name}}"
        ),
        environment=environment,
        compute=compute,
    )


def make_evaluate_component(environment: str, compute: str) -> command:
    """Return a model evaluation pipeline component."""
    return command(
        name="model_evaluate",
        display_name="Model Evaluation & Conditional Registration",
        description="Evaluates the model on the test set and registers it if it exceeds the accuracy threshold.",
        inputs={
            "test_data": Input(type=AssetTypes.URI_FOLDER),
            "model_input": Input(type=AssetTypes.MLFLOW_MODEL),
            "accuracy_threshold": Input(type="number", default=0.80),
            "model_name": Input(type="string", default="portfolio-classifier"),
        },
        outputs={
            "evaluation_report": Output(type=AssetTypes.URI_FOLDER),
        },
        code="./src/steps/evaluate",
        command=(
            "python evaluate.py "
            "--test_data ${{inputs.test_data}} "
            "--model_input ${{inputs.model_input}} "
            "--evaluation_report ${{outputs.evaluation_report}} "
            "--accuracy_threshold ${{inputs.accuracy_threshold}} "
            "--model_name ${{inputs.model_name}}"
        ),
        environment=environment,
        compute=compute,
    )


# ---------------------------------------------------------------------------
# Full Pipeline Definition
# ---------------------------------------------------------------------------

def build_training_pipeline(
    raw_data_path: str,
    environment: str = "azureml:AzureML-sklearn-1.0-ubuntu20.04-py38-cpu:1",
    compute: str = "cpu-cluster",
    experiment_name: str = "portfolio-experiment",
):
    """
    Build and return the full 3-step Azure ML training pipeline.

    Args:
        raw_data_path: Path or URI to the raw input data.
        environment: Azure ML environment name and version.
        compute: Compute cluster name.
        experiment_name: MLflow experiment name for tracking.

    Returns:
        Configured Azure ML pipeline job.
    """
    data_prep = make_data_prep_component(environment, compute)
    train = make_train_component(environment, compute)
    evaluate = make_evaluate_component(environment, compute)

    @pipeline(
        name="end_to_end_training_pipeline",
        description="Data prep → training → evaluation pipeline for DP-100 portfolio",
    )
    def training_pipeline(raw_data, experiment_name):
        prep_step = data_prep(raw_data=raw_data)
        train_step = train(
            train_data=prep_step.outputs.train_data,
            experiment_name=experiment_name,
        )
        evaluate_step = evaluate(
            test_data=prep_step.outputs.test_data,
            model_input=train_step.outputs.model_output,
        )
        return {"evaluation_report": evaluate_step.outputs.evaluation_report}

    return training_pipeline(
        raw_data=Input(type=AssetTypes.URI_FOLDER, path=raw_data_path),
        experiment_name=experiment_name,
    )


# ---------------------------------------------------------------------------
# Model Deployment
# ---------------------------------------------------------------------------

def deploy_model_to_endpoint(
    ml_client: MLClient,
    model_name: str,
    endpoint_name: str,
    instance_type: str = "Standard_DS3_v2",
    instance_count: int = 1,
):
    """
    Deploy a registered model to a managed online endpoint.

    Args:
        ml_client: Authenticated MLClient.
        model_name: Name of the registered model in Azure ML.
        endpoint_name: Name for the online endpoint.
        instance_type: VM size for the deployment.
        instance_count: Number of instances.
    """
    # Create the endpoint
    endpoint = ManagedOnlineEndpoint(
        name=endpoint_name,
        description=f"Online endpoint for {model_name}",
        auth_mode="key",
    )
    ml_client.online_endpoints.begin_create_or_update(endpoint).result()
    print(f"Endpoint '{endpoint_name}' created.")

    # Get the latest registered model
    model = ml_client.models.get(name=model_name, label="latest")

    # Create the deployment
    deployment = ManagedOnlineDeployment(
        name="blue",
        endpoint_name=endpoint_name,
        model=model,
        instance_type=instance_type,
        instance_count=instance_count,
    )
    ml_client.online_deployments.begin_create_or_update(deployment).result()

    # Route 100% traffic to this deployment
    endpoint.traffic = {"blue": 100}
    ml_client.online_endpoints.begin_create_or_update(endpoint).result()

    scoring_uri = ml_client.online_endpoints.get(endpoint_name).scoring_uri
    print(f"Model deployed. Scoring URI: {scoring_uri}")
    return scoring_uri


# ---------------------------------------------------------------------------
# Quick entry point
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    print("Azure ML Pipeline Builder loaded.")
    print("To run the pipeline:")
    print("  1. Set up your Azure ML workspace credentials.")
    print("  2. Call build_training_pipeline() with your data path.")
    print("  3. Submit the returned pipeline job to Azure ML.")
