# Databricks notebook source
# MAGIC %md
# MAGIC # 03 · Entrenamiento con MLflow 3 y Feature Store
# MAGIC
# MAGIC **Módulos M-02 (MLflow 3) y M-04 (Model Registry en UC)**
# MAGIC
# MAGIC Flujo:
# MAGIC 1. **Training set** con `FeatureLookup` → *point-in-time join* con `card_features` y lookup de `merchant_features`.
# MAGIC 2. **Split temporal**: los últimos `holdout_days` días quedan como prueba.
# MAGIC 3. **Optimización de hiperparámetros** con Optuna; cada intento es un *run* anidado en MLflow (comparables en la UI).
# MAGIC 4. **Evaluación** del mejor modelo con `mlflow.models.evaluate`.
# MAGIC 5. **Registro** en Unity Catalog con `fe.log_model` (guarda el linaje de features: el modelo sabe qué features buscar en batch y en tiempo real).
# MAGIC
# MAGIC Si se pasa `deployment_job_id`, el modelo queda vinculado a un **MLflow deployment job**: cada nueva versión
# MAGIC dispara automáticamente evaluación → aprobación → despliegue (notebooks 04, aux_aprobacion y 05).

# COMMAND ----------

# MAGIC %pip install -q "mlflow[databricks]>=3.1" "databricks-feature-engineering>=0.13" lightgbm optuna

# COMMAND ----------

dbutils.library.restartPython()

# COMMAND ----------

dbutils.widgets.text("catalog", "", "Catálogo (vacío = el del usuario)")
dbutils.widgets.text("schema", "dev", "Esquema (ambiente)")
dbutils.widgets.text("model_name", "fraud_detector", "Modelo")
dbutils.widgets.text("experiment_name", "", "Experimento MLflow (vacío = por defecto)")
dbutils.widgets.text("deployment_job_id", "", "ID del deployment job (opcional)")
dbutils.widgets.text("n_trials", "10", "Intentos Optuna")
dbutils.widgets.text("holdout_days", "14", "Días de prueba")
dbutils.widgets.text("git_sha", "local", "Commit (lo envía CI/CD)")

# COMMAND ----------

import os
import sys
from datetime import timedelta

sys.path.insert(0, os.path.abspath(os.path.join(os.getcwd(), "..", "src")))

import mlflow
import numpy as np
import optuna
from databricks.feature_engineering import FeatureEngineeringClient, FeatureLookup
from mlflow import MlflowClient
from mlflow.exceptions import MlflowException
from pyspark.sql import functions as F
from sklearn.model_selection import train_test_split

from fraud_mlops.config import (CARD_FEATURES, LABEL_COLUMN, MERCHANT_FEATURES, REQUEST_COLUMNS,
                                config_from_widgets)
from fraud_mlops.training import build_pipeline, classification_metrics

cfg = config_from_widgets(dbutils)
mlflow.set_registry_uri("databricks-uc")
client = MlflowClient(registry_uri="databricks-uc")
fe = FeatureEngineeringClient()

user = spark.sql("SELECT current_user()").first()[0]
experiment_name = dbutils.widgets.get("experiment_name") or cfg.experiment_path(user)
mlflow.set_experiment(experiment_name)
print(f"Modelo: {cfg.model_name}\nExperimento: {experiment_name}")

# COMMAND ----------

# MAGIC %md ## 1. Training set con point-in-time lookups

# COMMAND ----------

labels = spark.table(cfg.transactions_table).select(
    "transaction_id", "card_id", "merchant_id", "ts", *REQUEST_COLUMNS, LABEL_COLUMN
)
holdout_days = int(dbutils.widgets.get("holdout_days"))
cutoff = labels.agg(F.max("ts")).first()[0] - timedelta(days=holdout_days)

feature_lookups = [
    FeatureLookup(
        table_name=cfg.card_features_table,
        lookup_key="card_id",
        timestamp_lookup_key="ts",  # solo valores con feature_ts <= ts de la transacción
        feature_names=CARD_FEATURES,
    ),
    FeatureLookup(
        table_name=cfg.merchant_features_table,
        lookup_key="merchant_id",
        feature_names=MERCHANT_FEATURES,
    ),
]
exclude = ["transaction_id", "card_id", "merchant_id", "ts"]


def training_set_for(df):
    return fe.create_training_set(df=df, feature_lookups=feature_lookups, label=LABEL_COLUMN, exclude_columns=exclude)


train_set = training_set_for(labels.where(F.col("ts") <= F.lit(cutoff)))
test_set = training_set_for(labels.where(F.col("ts") > F.lit(cutoff)))
train_pdf = train_set.load_df().toPandas()
test_pdf = test_set.load_df().toPandas()

X_train, y_train = train_pdf.drop(columns=[LABEL_COLUMN]), train_pdf[LABEL_COLUMN]
X_test, y_test = test_pdf.drop(columns=[LABEL_COLUMN]), test_pdf[LABEL_COLUMN]
pos_rate = y_train.mean()
scale_pos_weight = float(np.sqrt((1 - pos_rate) / pos_rate))  # compensa el desbalance sin sacrificar precision
print(f"Train: {len(X_train):,} | Test: {len(X_test):,} (desde {cutoff:%Y-%m-%d}) | fraude train: {pos_rate:.2%}")
display(train_pdf.head(5))

# COMMAND ----------

# MAGIC %md ## 2. Optimización de hiperparámetros (runs anidados)
# MAGIC `mlflow.autolog` registra parámetros y métricas de cada intento automáticamente.

# COMMAND ----------

mlflow.sklearn.autolog(log_models=False, log_datasets=False, silent=True)
X_tr, X_val, y_tr, y_val = train_test_split(X_train, y_train, test_size=0.2, stratify=y_train, random_state=42)


def objective(trial):
    params = {
        "n_estimators": trial.suggest_int("n_estimators", 100, 500),
        "learning_rate": trial.suggest_float("learning_rate", 0.02, 0.2, log=True),
        "num_leaves": trial.suggest_int("num_leaves", 15, 63),
        "min_child_samples": trial.suggest_int("min_child_samples", 20, 200),
        "subsample": trial.suggest_float("subsample", 0.6, 1.0),
        "subsample_freq": 1,
        "colsample_bytree": trial.suggest_float("colsample_bytree", 0.6, 1.0),
    }
    with mlflow.start_run(nested=True, run_name=f"trial_{trial.number}"):
        model = build_pipeline(params, scale_pos_weight).fit(X_tr, y_tr)
        metrics = classification_metrics(y_val, model.predict_proba(X_val)[:, 1])
        mlflow.log_metrics({f"val_{k}": v for k, v in metrics.items()})
        return metrics["pr_auc"]


optuna.logging.set_verbosity(optuna.logging.WARNING)
with mlflow.start_run(run_name="hpo_lightgbm") as hpo_run:
    study = optuna.create_study(direction="maximize")
    study.optimize(objective, n_trials=int(dbutils.widgets.get("n_trials")))
    mlflow.log_params({f"best_{k}": v for k, v in study.best_params.items()})
    mlflow.log_metric("best_val_pr_auc", study.best_value)
print("Mejores parámetros:", study.best_params)

# COMMAND ----------

# MAGIC %md ## 3. Entrenar el mejor modelo, evaluar y registrar en Unity Catalog

# COMMAND ----------

mlflow.sklearn.autolog(disable=True)

# Crear/actualizar el modelo registrado ANTES de crear la versión: la descripción (model card) y el
# vínculo con el deployment job deben existir cuando la nueva versión dispara el deployment job.
MODEL_CARD = (
    "## Modelo de detección de fraude en transacciones con tarjeta\n"
    "- **Tipo**: clasificación binaria (LightGBM + preprocesamiento sklearn)\n"
    "- **Etiqueta**: `is_fraud`\n"
    f"- **Features**: `{cfg.card_features_table}` (point-in-time) y `{cfg.merchant_features_table}`\n"
    "- **Métricas clave**: recall, precision, PR-AUC (clases desbalanceadas)\n"
    "- **Dueño**: CoE de ML · **Uso**: scoring batch, streaming y tiempo real\n"
    "- **Ciclo de vida**: alias `Challenger` (validado) → `Champion` (en producción)"
)
deployment_job_id = dbutils.widgets.get("deployment_job_id").strip() or None
try:
    client.get_registered_model(cfg.model_name)
    exists = True
except MlflowException as e:
    if e.error_code != "RESOURCE_DOES_NOT_EXIST":
        raise
    exists = False

if not exists:
    client.create_registered_model(cfg.model_name, description=MODEL_CARD, deployment_job_id=deployment_job_id)
else:
    try:
        client.update_registered_model(cfg.model_name, description=MODEL_CARD, deployment_job_id=deployment_job_id)
    except MlflowException as e:
        # El modelo ya está vinculado a OTRO deployment job (p.ej. el bundle se redesplegó con otro nombre
        # y el job es nuevo): UC exige desvincular el anterior ("") antes de vincular el nuevo.
        if "clearing the existing one" not in str(e):
            raise
        print("El modelo estaba vinculado a otro deployment job: se desvincula y se vincula el actual")
        client.update_registered_model(cfg.model_name, deployment_job_id="")
        client.update_registered_model(cfg.model_name, description=MODEL_CARD, deployment_job_id=deployment_job_id)
if deployment_job_id:
    print(f"Modelo vinculado al deployment job {deployment_job_id}")

best_params = {**study.best_params, "subsample_freq": 1}
with mlflow.start_run(run_name="best_model") as run:
    model = build_pipeline(best_params, scale_pos_weight).fit(X_train, y_train)
    test_metrics = classification_metrics(y_test, model.predict_proba(X_test)[:, 1])
    mlflow.log_params({**best_params, "scale_pos_weight": scale_pos_weight, "holdout_days": holdout_days})
    mlflow.log_metrics({f"test_{k}": v for k, v in test_metrics.items()})
    mlflow.set_tags({"git_sha": dbutils.widgets.get("git_sha"), "ambiente": cfg.schema, "hpo_run_id": hpo_run.info.run_id})

    # MLflow Evaluation: matriz de confusión, métricas estándar y gráficos como artefactos del run.
    try:
        eval_df = X_test.assign(**{LABEL_COLUMN: y_test.values})
        mlflow.models.evaluate(
            model=lambda df: model.predict(df), data=eval_df, targets=LABEL_COLUMN,
            model_type="classifier", evaluator_config={"log_model_explainability": False},
        )
    except Exception as e:
        print(f"Aviso: mlflow.models.evaluate no se pudo ejecutar: {e}")

    fe.log_model(
        model=model,
        artifact_path="model",
        flavor=mlflow.sklearn,
        training_set=train_set,  # <- linaje de features: lookups automáticos en batch y serving
        registered_model_name=cfg.model_name,
        infer_input_example=True,
    )

print({k: round(v, 4) for k, v in test_metrics.items()})

# COMMAND ----------

# MAGIC %md ## 4. Metadatos de gobierno (model card, tags) y valores para las siguientes tareas

# COMMAND ----------

# En UC, search_model_versions solo admite filtrar por nombre: filtramos el run_id en Python.
versions = [v for v in client.search_model_versions(f"name='{cfg.model_name}'") if v.run_id == run.info.run_id]
model_version = max(int(v.version) for v in versions)

# Nota: `fraude_estado_validacion` lo asigna el notebook 04 (puede estar corriendo ya en el deployment job).
for key, value in {
    "fraude_git_sha": dbutils.widgets.get("git_sha"),
    "fraude_training_table": cfg.transactions_table,
    "fraude_trained_by": user,
    "fraude_training_cutoff": f"{cutoff:%Y-%m-%d}",
    "fraude_test_pr_auc": f"{test_metrics['pr_auc']:.4f}",
}.items():
    client.set_model_version_tag(cfg.model_name, str(model_version), key, value)

dbutils.jobs.taskValues.set("model_version", str(model_version))
dbutils.jobs.taskValues.set("model_uri", f"models:/{cfg.model_name}/{model_version}")
print(f"Registrado {cfg.model_name} versión {model_version}")
