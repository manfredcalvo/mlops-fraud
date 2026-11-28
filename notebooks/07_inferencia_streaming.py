# Databricks notebook source
# MAGIC %md
# MAGIC # 07 · Inferencia en streaming (opcional)
# MAGIC
# MAGIC **Módulo M-06 · Criterio 3a (fraude en streaming)**
# MAGIC
# MAGIC Structured Streaming lee las transacciones **nuevas** de la tabla Delta (en producción sería un tópico de Kafka),
# MAGIC las enriquece con los features y las puntúa con el `@Champion`:
# MAGIC
# MAGIC 1. **Modelo como Spark UDF** (`mlflow.pyfunc.spark_udf`): se carga una vez y se aplica a cada micro-batch.
# MAGIC 2. **Features con un stream-static join**: cada transacción nueva se une con el valor **más reciente** de
# MAGIC    `card_features` y con `merchant_features`, igual que hace el endpoint en tiempo real con el online store.
# MAGIC    La tabla estática se relee en cada micro-batch, así que siempre se usan los features actualizados.
# MAGIC 3. **Checkpoint**: guarda hasta dónde se procesó; cada ejecución solo procesa lo nuevo.
# MAGIC
# MAGIC > ¿Por qué no `foreachBatch` + `fe.score_batch`? En serverless, la función de `foreachBatch` corre en un proceso
# MAGIC > aislado **sin credenciales del workspace**, así que el cliente de Feature Engineering no puede llamar a las APIs.
# MAGIC > El patrón UDF + stream-static join no necesita llamadas a APIs dentro del stream.
# MAGIC
# MAGIC Ejercicio:
# MAGIC 1. Ejecute este notebook: la primera vez procesa la llegada más reciente de transacciones.
# MAGIC 2. Ejecute `aux_simular_nuevas_transacciones`.
# MAGIC 3. Vuelva a ejecutar este notebook → solo se procesan las transacciones nuevas.
# MAGIC 4. Ejecútelo una vez más sin datos nuevos → no procesa nada.
# MAGIC
# MAGIC > En serverless se usa `trigger(availableNow=True)` (procesa lo pendiente y termina). Para latencia de
# MAGIC > milisegundos sobre Kafka se usaría un trigger continuo / Real-Time Mode en cómputo clásico, o el endpoint de Model Serving.

# COMMAND ----------

# MAGIC %pip install -q "mlflow[databricks]>=3.1" lightgbm

# COMMAND ----------

dbutils.library.restartPython()

# COMMAND ----------

dbutils.widgets.text("catalog", "", "Catálogo (vacío = el del usuario)")
dbutils.widgets.text("schema", "dev", "Esquema (ambiente)")
dbutils.widgets.text("model_name", "fraud_detector", "Modelo")

# COMMAND ----------

import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.getcwd(), "..", "src")))

import mlflow
from mlflow import MlflowClient
from pyspark.sql import Window
from pyspark.sql import functions as F

from fraud_mlops.config import CARD_FEATURES, CHAMPION_ALIAS, MERCHANT_FEATURES, config_from_widgets

cfg = config_from_widgets(dbutils)
mlflow.set_registry_uri("databricks-uc")
champion = MlflowClient(registry_uri="databricks-uc").get_model_version_by_alias(cfg.model_name, CHAMPION_ALIAS)
model_uri = f"models:/{cfg.model_name}/{champion.version}"
checkpoint = f"{cfg.volume_path}/checkpoints/streaming_fraude"
print(f"Modelo: {cfg.model_name} @{CHAMPION_ALIAS} = v{champion.version}")

# COMMAND ----------

# MAGIC %md ## 1. Modelo como Spark UDF
# MAGIC Las columnas de entrada salen de la firma (signature) del modelo registrado.

# COMMAND ----------

# Un modelo registrado con `fe.log_model` no se puede cargar con `mlflow.pyfunc.spark_udf` (solo con
# `score_batch` o serving). Adentro trae empaquetado el modelo de scikit-learn original: lo ubicamos
# (la carpeta cuyo MLmodel tiene el flavor sklearn) y ese es el que usamos como UDF.
import pathlib

import yaml

local_dir = mlflow.artifacts.download_artifacts(artifact_uri=model_uri)
raw_model_dir = next(
    str(m.parent) for m in pathlib.Path(local_dir).rglob("MLmodel")
    if "sklearn" in (yaml.safe_load(m.read_text()).get("flavors") or {})
)
# El pipeline de sklearn ajustado guarda las columnas con las que se entrenó.
input_cols = list(mlflow.sklearn.load_model(raw_model_dir).feature_names_in_)
predict = mlflow.pyfunc.spark_udf(spark, raw_model_dir, result_type="double", env_manager="local")
print("Modelo sklearn:", raw_model_dir, "\nEntradas:", input_cols)

# COMMAND ----------

# MAGIC %md ## 2. Features: valor más reciente por tarjeta + snapshot del comercio

# COMMAND ----------

latest_card_features = (
    spark.table(cfg.card_features_table)
    .withColumn("rn", F.row_number().over(Window.partitionBy("card_id").orderBy(F.desc("feature_ts"))))
    .where("rn = 1")
    .select("card_id", *CARD_FEATURES)
)
merchant_features = spark.table(cfg.merchant_features_table).select("merchant_id", *MERCHANT_FEATURES)

# COMMAND ----------

# MAGIC %md ## 3. Stream: nuevas transacciones → features → predicción → tabla Delta

# COMMAND ----------

# Punto de partida (solo la primera vez; después manda el checkpoint).
# Ojo: `startingVersion="latest"` + `availableNow` no sirve aquí: si no hay datos nuevos el stream termina
# sin guardar offsets y la siguiente ejecución vuelve a empezar en "latest", así que nunca procesa nada.
# Usamos la última versión que ESCRIBIÓ datos: la primera ejecución procesa la llegada más reciente.
# (La última versión puede ser un OPTIMIZE automático de predictive optimization, que no trae filas nuevas.)
current_version = (
    spark.sql(f"DESCRIBE HISTORY {cfg.transactions_table}")
    .where(F.col("operation").isin("WRITE", "MERGE", "STREAMING UPDATE", "CREATE TABLE AS SELECT",
                                   "CREATE OR REPLACE TABLE AS SELECT"))
    .agg(F.max("version")).first()[0]
)

scored = (
    spark.readStream.option("startingVersion", str(current_version)).table(cfg.transactions_table)
    .join(latest_card_features, "card_id", "left")      # stream-static join
    .join(merchant_features, "merchant_id", "left")
    .withColumn("prediction", predict(F.struct(*[F.col(c) for c in input_cols])).cast("long"))
    .withColumn("model_version", F.lit(champion.version))
    .withColumn("scoring_ts", F.current_timestamp())
)

query = (
    scored.writeStream
    .option("checkpointLocation", checkpoint)
    .option("mergeSchema", "true")
    .trigger(availableNow=True)
    .toTable(cfg.streaming_predictions_table)
)
query.awaitTermination()
progress = query.recentProgress
print(f"Micro-batches: {len(progress)} | filas procesadas: {sum(p['numInputRows'] for p in progress):,}")

# COMMAND ----------

if spark.catalog.tableExists(cfg.streaming_predictions_table):
    display(spark.table(cfg.streaming_predictions_table)
            .groupBy(F.date_trunc("minute", "scoring_ts").alias("ejecucion"))
            .agg(F.count("*").alias("transacciones"), F.sum("prediction").alias("alertas"),
                 F.sum("is_fraud").alias("fraudes_reales"))
            .orderBy(F.desc("ejecucion")))
