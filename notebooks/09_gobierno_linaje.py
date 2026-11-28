# Databricks notebook source
# MAGIC %md
# MAGIC # 09 · Gobierno de modelos y evidencia para auditoría
# MAGIC
# MAGIC **Módulo M-08** — ¿Quién entrenó, validó, aprobó y desplegó cada versión? ¿Con qué datos y qué código?
# MAGIC
# MAGIC Todo esto ya está capturado por la plataforma; aquí lo consolidamos en un **paquete de evidencia**:
# MAGIC 1. Historial de versiones del modelo: aliases, tags de validación/aprobación/despliegue, commit de Git.
# MAGIC 2. Run de entrenamiento: parámetros, métricas, usuario.
# MAGIC 3. Linaje en Unity Catalog: tabla → features → modelo (system table `system.access.table_lineage`).
# MAGIC 4. Audit logs: acciones sobre el modelo (`system.access.audit`).
# MAGIC
# MAGIC > Las system tables requieren permisos de lectura sobre `system.access`; si el laboratorio no los tiene, esas celdas lo indican.

# COMMAND ----------

# MAGIC %pip install -q "mlflow[databricks]>=3.1"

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

import pandas as pd
from mlflow import MlflowClient

from fraud_mlops.config import config_from_widgets

cfg = config_from_widgets(dbutils)
client = MlflowClient(registry_uri="databricks-uc")

# COMMAND ----------

# MAGIC %md ## 1-2. Historial de versiones + run de entrenamiento

# COMMAND ----------

registered = client.get_registered_model(cfg.model_name)
aliases_by_version = {}
for alias, version in (registered.aliases or {}).items():
    aliases_by_version.setdefault(str(version), []).append(alias)

rows = []
for found in client.search_model_versions(f"name='{cfg.model_name}'"):
    # En UC, search_model_versions no trae los tags: se consulta cada versión completa.
    mv = client.get_model_version(cfg.model_name, found.version)
    run = client.get_run(mv.run_id) if mv.run_id else None
    t = mv.tags if isinstance(mv.tags, dict) else {}
    rows.append({
        "model_name": cfg.model_name,
        "version": int(mv.version),
        "aliases": ",".join(aliases_by_version.get(str(mv.version), [])),
        "created_by": mv.user_id,
        "created_at": pd.to_datetime(mv.creation_timestamp, unit="ms"),
        "git_sha": t.get("fraude_git_sha"),
        "training_table": t.get("fraude_training_table"),
        "training_cutoff": t.get("fraude_training_cutoff"),
        "estado_validacion": t.get("fraude_estado_validacion"),
        "validation_f1": t.get("fraude_validation_f1"),
        "approval": t.get("Approval_Check"),
        "deployed_by": t.get("fraude_deployed_by"),
        "promoted_by": t.get("fraude_promoted_by"),
        "test_pr_auc": run.data.metrics.get("test_pr_auc") if run else None,
        "run_id": mv.run_id,
    })
evidence = spark.createDataFrame(pd.DataFrame(rows).sort_values("version"))
evidence.write.mode("overwrite").option("overwriteSchema", "true").saveAsTable(cfg.audit_table)
display(evidence)

# COMMAND ----------

# MAGIC %md ## 3. Linaje (system tables)
# MAGIC También visible en la UI: **Catalog Explorer → modelo → Lineage**.

# COMMAND ----------

try:
    display(spark.sql(f"""
        SELECT event_time, source_table_full_name, target_table_full_name, entity_type, created_by
        FROM system.access.table_lineage
        WHERE (source_table_full_name LIKE '{cfg.prefix}.%' OR target_table_full_name LIKE '{cfg.prefix}.%')
          AND event_date >= current_date() - INTERVAL 7 DAYS
        ORDER BY event_time DESC LIMIT 100
    """))
except Exception as e:
    print(f"No hay acceso a system.access.table_lineage: {e}")

# COMMAND ----------

# MAGIC %md ## 4. Audit logs sobre el modelo

# COMMAND ----------

try:
    display(spark.sql(f"""
        SELECT event_time, user_identity.email AS usuario, action_name, request_params
        FROM system.access.audit
        WHERE service_name = 'unityCatalog'
          AND action_name ILIKE '%model%'
          AND to_json(request_params) LIKE '%{cfg.model_short_name}%'
          AND event_date >= current_date() - INTERVAL 7 DAYS
        ORDER BY event_time DESC LIMIT 100
    """))
except Exception as e:
    print(f"No hay acceso a system.access.audit: {e}")
