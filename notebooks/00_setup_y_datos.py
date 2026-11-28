# Databricks notebook source
# MAGIC %md
# MAGIC # 00 · Setup y datos sintéticos
# MAGIC
# MAGIC **Módulo M-01 · Visión general de ML en Databricks**
# MAGIC
# MAGIC Este notebook prepara el ambiente del laboratorio:
# MAGIC 1. Verifica el esquema del ambiente (`<catálogo>.dev`, `.stage` o `.prod`; si el widget `catalog` está vacío, el catálogo se deriva del usuario, como lo crea Vocareum) y crea un volumen de trabajo.
# MAGIC 2. Genera datos **sintéticos** de transacciones con tarjeta (~300 mil transacciones, ~1.5 % de fraude, montos en COP).
# MAGIC 3. Los guarda como tablas Delta gobernadas por Unity Catalog.
# MAGIC
# MAGIC | Tabla | Descripción |
# MAGIC |---|---|
# MAGIC | `cards` | Dimensión de tarjetas/clientes (segmento, edad, monto típico) |
# MAGIC | `merchants` | Dimensión de comercios (categoría, ciudad, score de riesgo) |
# MAGIC | `transactions` | Transacciones con la etiqueta `is_fraud` |
# MAGIC
# MAGIC > El mismo notebook se ejecuta en cada ambiente: solo cambia el parámetro `schema`. Esto es el principio **"deploy code, not models"**.

# COMMAND ----------

# MAGIC %md ## Parámetros

# COMMAND ----------

dbutils.widgets.text("catalog", "", "Catálogo (vacío = el del usuario)")
dbutils.widgets.text("schema", "dev", "Esquema (ambiente)")
dbutils.widgets.text("n_days", "90", "Días de historia")
dbutils.widgets.text("txns_per_day", "3300", "Transacciones por día")
dbutils.widgets.dropdown("reset", "false", ["false", "true"], "Regenerar datos")

# COMMAND ----------

import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.getcwd(), "..", "src")))

from fraud_mlops.config import config_from_widgets
from fraud_mlops.data_generation import default_start, generate_cards, generate_merchants, generate_transactions

cfg = config_from_widgets(dbutils)
n_days = int(dbutils.widgets.get("n_days"))
txns_per_day = int(dbutils.widgets.get("txns_per_day"))
reset = dbutils.widgets.get("reset") == "true"
print(f"Ambiente: {cfg.prefix}")

# COMMAND ----------

# MAGIC %md ## 1. Esquema y volumen
# MAGIC En el laboratorio los esquemas `dev`, `stage` y `prod` ya existen dentro del catálogo del participante; el `CREATE ... IF NOT EXISTS` es idempotente.

# COMMAND ----------

try:
    spark.sql(f"CREATE SCHEMA IF NOT EXISTS {cfg.prefix}")
except Exception as e:  # sin permisos de creación: el esquema debe existir previamente
    print(f"Aviso: no se pudo crear el esquema ({e}). Se asume que ya existe.")
spark.sql(f"CREATE VOLUME IF NOT EXISTS {cfg.prefix}.{cfg.volume_name}")
spark.sql(f"COMMENT ON SCHEMA {cfg.prefix} IS 'Workshop MLOps - detección de fraude (ambiente {cfg.schema})'")

# COMMAND ----------

# MAGIC %md ## 2. Generación de datos sintéticos

# COMMAND ----------

if spark.catalog.tableExists(cfg.transactions_table) and not reset:
    n = spark.table(cfg.transactions_table).count()
    print(f"{cfg.transactions_table} ya existe ({n:,} filas). Use reset=true para regenerar.")
    dbutils.notebook.exit("skipped")

# Semilla distinta por ambiente: cada ambiente tiene "sus propios" datos.
seed = {"dev": 7, "stage": 11, "prod": 13}.get(cfg.schema, 7)

cards_pdf = generate_cards(n_cards=5000, seed=seed)
merchants_pdf = generate_merchants(n_merchants=400, seed=seed)
txns_pdf = generate_transactions(
    cards_pdf, merchants_pdf, start=default_start(n_days), n_days=n_days, txns_per_day=txns_per_day, seed=seed
)
print(f"Transacciones: {len(txns_pdf):,} | tasa de fraude: {txns_pdf['is_fraud'].mean():.2%}")

# COMMAND ----------

# MAGIC %md ## 3. Escritura en Unity Catalog

# COMMAND ----------

from pyspark.sql import functions as F

def write(pdf, table, comment):
    (spark.createDataFrame(pdf).write.mode("overwrite").option("overwriteSchema", "true").saveAsTable(table))
    spark.sql(f"COMMENT ON TABLE {table} IS '{comment}'")

write(cards_pdf, cfg.cards_table, "Dimensión de tarjetas (sintética)")
write(merchants_pdf, cfg.merchants_table, "Dimensión de comercios (sintética)")

txns_df = spark.createDataFrame(txns_pdf).withColumn("ts", F.col("ts").cast("timestamp"))
txns_df.write.mode("overwrite").option("overwriteSchema", "true").saveAsTable(cfg.transactions_table)
spark.sql(f"COMMENT ON TABLE {cfg.transactions_table} IS 'Transacciones con tarjeta y etiqueta is_fraud (sintéticas)'")

display(spark.table(cfg.transactions_table).limit(10))

# COMMAND ----------

display(spark.sql(f"""
SELECT channel, count(*) AS transacciones, round(avg(is_fraud) * 100, 2) AS pct_fraude
FROM {cfg.transactions_table}
GROUP BY channel ORDER BY pct_fraude DESC
"""))
