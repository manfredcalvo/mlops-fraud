# Databricks notebook source
# MAGIC %md
# MAGIC # 02b · (Opcional) Feature Views: features declarativos
# MAGIC
# MAGIC **Módulo M-03 · Feature Store** — alternativa declarativa al notebook `02_feature_engineering`.
# MAGIC
# MAGIC > ⚠️ **Public Preview**: requiere `databricks-feature-engineering>=0.16` y que un admin habilite *Feature Views*
# MAGIC > en la página **Previews** del workspace. El flujo principal del laboratorio (02 → 03) **no** depende de este notebook.
# MAGIC
# MAGIC | | `02_feature_engineering` (feature tables) | `02b_feature_views` (Feature Views) |
# MAGIC |---|---|---|
# MAGIC | Definición | Código PySpark con funciones de ventana (`src/fraud_mlops/features.py`) | Declaración: *"suma de `amount` en 7 días por `card_id`"* |
# MAGIC | Point-in-time | `feature_ts` + `timestamp_lookup_key` (lo diseñamos nosotros) | Automático según `timeseries_column` |
# MAGIC | Backfill / refresco | Lo orquesta nuestro job | Pipeline administrado (`materialize_features` + cron) |
# MAGIC | Online (Lakebase) | `publish_table` | `OnlineStoreConfig` en `materialize_features` |
# MAGIC | Training set | `FeatureLookup` | `features=[Feature, ...]` |
# MAGIC
# MAGIC En este notebook:
# MAGIC 1. Declaramos los mismos features de comportamiento de la tarjeta como Feature Views (prefijo `fv_`).
# MAGIC 2. Los previsualizamos con `compute_features` y los registramos en Unity Catalog.
# MAGIC 3. Entrenamos un modelo de comparación con `create_training_set(features=...)` y comparamos métricas con el modelo principal.
# MAGIC 4. (Opcional) Materializamos a Delta (offline) y Lakebase (online).
# MAGIC
# MAGIC El modelo de comparación **solo se registra en MLflow** (no en `fraud_detector`), para no disparar el deployment job.

# COMMAND ----------

# MAGIC %pip install -q "mlflow[databricks]>=3.1" "databricks-feature-engineering>=0.16" lightgbm

# COMMAND ----------

dbutils.library.restartPython()

# COMMAND ----------

dbutils.widgets.text("catalog", "", "Catálogo (vacío = el del usuario)")
dbutils.widgets.text("schema", "dev", "Esquema (ambiente)")
dbutils.widgets.text("online_store_name", "fraud-online-store", "Online store")
dbutils.widgets.text("holdout_days", "14", "Días de prueba")
dbutils.widgets.dropdown("materialize", "false", ["false", "true"], "Materializar offline + online")

# COMMAND ----------

import os
import sys
from datetime import timedelta

sys.path.insert(0, os.path.abspath(os.path.join(os.getcwd(), "..", "src")))

import mlflow
import numpy as np
from databricks.feature_engineering import FeatureEngineeringClient
from databricks.feature_engineering.entities import (
    AggregationFunction,
    Avg,
    Count,
    CronSchedule,
    DeltaTableSource,
    Feature,
    Max,
    OfflineStoreConfig,
    OnlineStoreConfig,
    SlidingWindow,
    Sum,
)
from pyspark.sql import functions as F

from fraud_mlops.config import LABEL_COLUMN, REQUEST_COLUMNS, config_from_widgets
from fraud_mlops.training import classification_metrics

cfg = config_from_widgets(dbutils)
fe = FeatureEngineeringClient()
mlflow.set_registry_uri("databricks-uc")
user = spark.sql("SELECT current_user()").first()[0]
mlflow.set_experiment(cfg.experiment_path(user))

# COMMAND ----------

# MAGIC %md ## 1. Declarar los features
# MAGIC Fuente: la tabla `transactions`. Entidad: `card_id`. Tiempo: `ts`.
# MAGIC `SlidingWindow(7 días, se desliza 1 día)` ≈ las ventanas de 7/30 días que calculamos a mano en `features.py`.

# COMMAND ----------

source = DeltaTableSource(catalog_name=cfg.catalog, schema_name=cfg.schema, table_name="transactions")


def window(days: int) -> SlidingWindow:
    return SlidingWindow(window_duration=timedelta(days=days), slide_duration=timedelta(days=1))


FEATURE_SPECS = {
    # nombre: (operador, días)
    "fv_card_txn_count_7d": (Count(input="transaction_id"), 7),
    "fv_card_amount_sum_7d": (Sum(input="amount"), 7),
    "fv_card_amount_avg_30d": (Avg(input="amount"), 30),
    "fv_card_amount_max_30d": (Max(input="amount"), 30),
    "fv_card_intl_count_7d": (Sum(input="is_international"), 7),
    "fv_card_txn_count_30d": (Count(input="transaction_id"), 30),
}

local_features = [
    Feature(
        source=source,
        entity=["card_id"],
        timeseries_column="ts",
        function=AggregationFunction(operator=op, time_window=window(days)),
        name=name,
    )
    for name, (op, days) in FEATURE_SPECS.items()
]

# COMMAND ----------

# MAGIC %md ## 2. Previsualizar (sin registrar) y registrar en Unity Catalog

# COMMAND ----------

display(fe.compute_features(features=local_features).limit(10))

# COMMAND ----------

def register(feature: Feature) -> Feature:
    """Registra el feature; si ya existe (re-ejecución del notebook) usa el registrado."""
    try:
        return fe.register_feature(feature=feature, catalog_name=cfg.catalog, schema_name=cfg.schema)
    except Exception as e:
        if "already exists" not in str(e).lower():
            raise
        return fe.get_feature(full_name=f"{cfg.prefix}.{feature.name}")


features = [register(f) for f in local_features]
print("Feature Views registrados:", [f"{cfg.prefix}.{f.name}" for f in features])

# COMMAND ----------

# MAGIC %md ## 3. Training set con `features=` y modelo de comparación
# MAGIC Mismas transacciones, mismo split temporal y mismas columnas de la transacción que el notebook 03;
# MAGIC solo cambian los features de la tarjeta.

# COMMAND ----------

labels = spark.table(cfg.transactions_table).select("transaction_id", "card_id", "ts", *REQUEST_COLUMNS, LABEL_COLUMN)
cutoff = labels.agg(F.max("ts")).first()[0] - timedelta(days=int(dbutils.widgets.get("holdout_days")))
exclude = ["transaction_id", "card_id", "ts"]

train_set = fe.create_training_set(df=labels.where(F.col("ts") <= F.lit(cutoff)), features=features,
                                   label=LABEL_COLUMN, exclude_columns=exclude)
test_set = fe.create_training_set(df=labels.where(F.col("ts") > F.lit(cutoff)), features=features,
                                  label=LABEL_COLUMN, exclude_columns=exclude)
train_pdf, test_pdf = train_set.load_df().toPandas(), test_set.load_df().toPandas()
display(train_pdf.head(5))

# COMMAND ----------

from fraud_mlops.training import build_pipeline

feature_cols = [c for c in train_pdf.columns if c != LABEL_COLUMN]
numeric = [c for c in feature_cols if c != "channel"]
X_train, y_train = train_pdf[feature_cols], train_pdf[LABEL_COLUMN]
X_test, y_test = test_pdf[feature_cols], test_pdf[LABEL_COLUMN]
pos = y_train.mean()

# Mismo pipeline que el modelo principal (src/fraud_mlops/training.py): el SimpleImputer convierte los
# enteros nulos (Int64 + pandas.NA) que producen los Count/Sum de Feature Views.
model = build_pipeline({"n_estimators": 300, "learning_rate": 0.05, "num_leaves": 31},
                       float(np.sqrt((1 - pos) / pos)), numeric=numeric, categorical=["channel"])

with mlflow.start_run(run_name="feature_views_comparison") as run:
    model.fit(X_train, y_train)
    fv_metrics = classification_metrics(y_test, model.predict_proba(X_test)[:, 1])
    mlflow.log_metrics({f"test_{k}": v for k, v in fv_metrics.items()})
    mlflow.set_tags({"feature_api": "feature_views", "ambiente": cfg.schema})
    # Linaje de features en el modelo (sin registrarlo en UC -> no dispara el deployment job).
    fe.log_model(model=model, artifact_path="model", flavor=mlflow.sklearn, training_set=train_set)

print({k: round(v, 4) for k, v in fv_metrics.items()})

# COMMAND ----------

# MAGIC %md ### Comparación con el modelo principal (`@Champion`, feature tables)

# COMMAND ----------

import pandas as pd
from mlflow import MlflowClient

client = MlflowClient(registry_uri="databricks-uc")
rows = [{"enfoque": "Feature Views (02b)", **fv_metrics}]
try:
    champion = client.get_model_version_by_alias(cfg.model_name, "Champion")
    m = client.get_run(champion.run_id).data.metrics
    rows.append({"enfoque": f"Feature tables (02) · Champion v{champion.version}",
                 **{k: m.get(f"test_{k}") for k in fv_metrics}})
except Exception:
    print("No hay Champion todavía: ejecute los notebooks 03-05 para comparar.")
display(pd.DataFrame(rows))

# COMMAND ----------

# MAGIC %md
# MAGIC > ⚠️ **Limitación al servir en tiempo real**: con Feature Views, un endpoint de Model Serving le pasa al modelo
# MAGIC > **solo** los features declarados; las columnas que llegan con la transacción (`amount`, `channel`,
# MAGIC > `hour_of_day`, `is_international`) se descartan (MLflow lo advierte al hacer `fe.log_model`). Este modelo sirve
# MAGIC > para batch; para tiempo real habría que declarar esas columnas como valores del request o usar el flujo
# MAGIC > principal (feature tables + `FeatureLookup`), que es el que despliega el notebook 05.

# COMMAND ----------

# MAGIC %md ### Scoring batch con el linaje de Feature Views
# MAGIC Igual que con feature tables: solo se pasan la llave, el timestamp y las columnas de la transacción.

# COMMAND ----------

sample = labels.where(F.col("ts") > F.lit(cutoff)).limit(1000)
display(fe.score_batch(model_uri=f"runs:/{run.info.run_id}/model", df=sample)
        .select("transaction_id", "card_id", "amount", LABEL_COLUMN, "prediction"))

# COMMAND ----------

# MAGIC %md ## 4. (Opcional) Materializar: Delta (offline) + Lakebase (online)
# MAGIC Crea un pipeline administrado (Lakeflow Declarative Pipelines) que hace el backfill inmediatamente y luego
# MAGIC refresca según el cron. Para features de agregación el trigger debe ser un `CronSchedule`.
# MAGIC Requiere que exista el online store (lo crea el notebook 02).

# COMMAND ----------

if dbutils.widgets.get("materialize") == "true":
    fe.materialize_features(
        features=features,
        offline_config=OfflineStoreConfig(catalog_name=cfg.catalog, schema_name=cfg.schema,
                                          table_name_prefix="fv_card_features"),
        online_config=OnlineStoreConfig(catalog_name=cfg.catalog, schema_name=cfg.schema,
                                        table_name_prefix="fv_card_features_serving",
                                        online_store_name=cfg.online_store_name),
        trigger=CronSchedule(quartz_cron_expression="0 0 5 * * ?", timezone_id="America/Bogota"),
    )
    print("Materialización creada: revise Jobs & Pipelines y las tablas fv_card_features* en el esquema.")
else:
    print("materialize=false: se omite (cambie el widget para crear el pipeline de materialización).")
