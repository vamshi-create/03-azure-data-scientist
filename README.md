# Azure Data Scientist Associate (DP-100) — Portfolio Projects

[![Azure Data Scientist](https://img.shields.io/badge/Microsoft-Azure_Data_Scientist_DP--100-0078D4?style=flat&logo=microsoftazure)](https://tinyurl.com/bdzzfcex)
[![Python](https://img.shields.io/badge/Python-3.10+-3776AB?style=flat&logo=python)](https://python.org)
[![Azure ML](https://img.shields.io/badge/Azure_ML-2.x-0078D4?style=flat&logo=microsoftazure)](https://azure.microsoft.com/en-us/products/machine-learning)
[![MLflow](https://img.shields.io/badge/MLflow-Tracking-0194E2?style=flat)](https://mlflow.org)

End-to-end machine learning projects aligned with the **Microsoft Azure Data Scientist Associate (DP-100)** certification.  
[View Credential ↗](https://tinyurl.com/bdzzfcex)

---

## 📁 Project Structure

```
03-azure-data-scientist/
├── notebooks/
│   ├── 01_automl_classification.ipynb   # AutoML for tabular classification
│   └── 02_mlops_pipeline.ipynb          # MLflow tracking + Azure ML pipeline
├── src/
│   ├── azure_ml_pipeline.py             # Reusable Azure ML pipeline builder
│   └── mlflow_experiment.py             # MLflow experiment tracking helper
└── requirements.txt
```

---

## 🔬 Projects

### 1. AutoML — Binary Classification
**Notebook:** `notebooks/01_automl_classification.ipynb`

Uses Azure ML AutoML to train, evaluate, and deploy a binary classification model without manual algorithm selection.

**Topics covered:**
- Azure ML workspace and compute cluster setup
- Registering tabular datasets in Azure ML
- Configuring and running AutoML experiments
- Evaluating model explainability (feature importance)
- Registering and deploying the best model as a REST endpoint
- Sending inference requests to the deployed endpoint

### 2. MLOps Pipeline with MLflow
**Notebook:** `notebooks/02_mlops_pipeline.ipynb`

Builds an end-to-end ML pipeline with experiment tracking using MLflow, model versioning in the Azure ML Model Registry, and scheduled retraining.

**Topics covered:**
- MLflow experiment tracking (parameters, metrics, artifacts)
- Azure ML Pipeline components and data dependencies
- Model registration and versioning
- Scheduled pipeline triggers
- A/B deployment with traffic splitting

---

## 🛠️ Setup

```bash
pip install -r requirements.txt
```

Set your Azure ML workspace config:
```python
from azure.ai.ml import MLClient
from azure.identity import DefaultAzureCredential

ml_client = MLClient(
    DefaultAzureCredential(),
    subscription_id="<subscription-id>",
    resource_group_name="<resource-group>",
    workspace_name="<workspace-name>",
)
```

---

## 📚 Key DP-100 Topics Covered

| Topic | Implementation |
|---|---|
| Data ingestion & feature engineering | Pandas + Azure ML Data Assets |
| AutoML | Classification, regression, and forecasting runs |
| Hyperparameter tuning | Sweep jobs with Bayesian sampling |
| MLflow tracking | Parameters, metrics, models, artifacts |
| Model registration | Azure ML Model Registry with versioning |
| Deployment | Managed online endpoints + batch endpoints |
| Monitoring | Data drift detection and model performance tracking |
