# Databricks notebook source
# MAGIC %md
# MAGIC # 05 · Despliegue seguro: canary, promoción y rollback
# MAGIC
# MAGIC **Módulo M-07 · Model Serving** — tarea **deployment** del deployment job y job `model_promotion`.
# MAGIC
# MAGIC | `action` | Alias en UC | Tráfico en el endpoint |
# MAGIC |---|---|---|
# MAGIC | `canary` | Sin Champion → la versión pasa a `Champion` directamente | 100 % a la versión nueva |
# MAGIC | `canary` | Con Champion → la versión sigue como `Challenger` | Champion `100-canary_pct` % / Challenger `canary_pct` % |
# MAGIC | `promote` | `Challenger` → `Champion` | 100 % al nuevo Champion |
# MAGIC | `rollback` | Se elimina `Challenger` (tag `ROLLED_BACK`) | 100 % al Champion |
# MAGIC
# MAGIC El endpoint se actualiza **sin downtime**. La inferencia batch (notebook 06) siempre usa `@Champion`: sigue usando
# MAGIC la versión anterior hasta que se promueve la nueva → **el despliegue queda desacoplado de la inferencia**.
# MAGIC
# MAGIC Como el modelo se registró con `fe.log_model`, el endpoint busca los features automáticamente en el **online store**:
# MAGIC el cliente solo envía `card_id`, `merchant_id` y los datos de la transacción.

# COMMAND ----------

# MAGIC %pip install -q "mlflow[databricks]>=3.1" "databricks-sdk>=0.50"

# COMMAND ----------

dbutils.library.restartPython()

# COMMAND ----------

dbutils.widgets.text("model_name", "fraud_detector", "Modelo (corto, o nombre completo de UC)")
dbutils.widgets.text("model_version", "", "Versión (vacío = alias Challenger)")
dbutils.widgets.dropdown("action", "canary", ["canary", "promote", "rollback"], "Acción")
dbutils.widgets.text("canary_pct", "10", "% de tráfico canary")
dbutils.widgets.dropdown("deploy_endpoint", "true", ["true", "false"], "Actualizar endpoint de serving")
dbutils.widgets.text("workload_size", "Small", "Tamaño del endpoint")

# COMMAND ----------

import os
import sys
from datetime import datetime, timezone

sys.path.insert(0, os.path.abspath(os.path.join(os.getcwd(), "..", "src")))

from databricks.sdk import WorkspaceClient
from mlflow import MlflowClient

from fraud_mlops.config import CHALLENGER_ALIAS, CHAMPION_ALIAS, config_from_widgets
from fraud_mlops.serving import deploy_endpoint, enable_inference_table, plan_traffic

cfg = config_from_widgets(dbutils)
client = MlflowClient(registry_uri="databricks-uc")
w = WorkspaceClient()
action = dbutils.widgets.get("action")
canary_pct = int(dbutils.widgets.get("canary_pct"))
now = datetime.now(timezone.utc).isoformat(timespec="seconds")
user = spark.sql("SELECT current_user()").first()[0]


def alias_version(alias):
    try:
        return client.get_model_version_by_alias(cfg.model_name, alias).version
    except Exception:
        return None


def delete_alias(alias):
    try:
        client.delete_registered_model_alias(cfg.model_name, alias)
    except Exception:
        pass  # el alias no existía


champion, challenger = alias_version(CHAMPION_ALIAS), alias_version(CHALLENGER_ALIAS)
print(f"Antes  -> Champion: {champion} | Challenger: {challenger} | acción: {action}")

# COMMAND ----------

# MAGIC %md ## Actualizar aliases

# COMMAND ----------

if action == "canary":
    version = dbutils.widgets.get("model_version").strip() or challenger
    if version is None:
        raise Exception("No hay versión para desplegar (ni model_version ni alias Challenger).")
    if client.get_model_version(cfg.model_name, version).tags.get("fraude_estado_validacion") != "PASSED":
        raise Exception(f"La versión {version} no está validada (ejecute el notebook 04).")
    if version == champion:
        print(f"La versión {version} ya es Champion: no hay cambios de alias.")
        delete_alias(CHALLENGER_ALIAS)
        challenger = None
    elif champion is None:
        # Primer despliegue: no hay con quién comparar, pasa directo a Champion.
        client.set_registered_model_alias(cfg.model_name, CHAMPION_ALIAS, version)
        delete_alias(CHALLENGER_ALIAS)
        champion, challenger = version, None
    else:
        client.set_registered_model_alias(cfg.model_name, CHALLENGER_ALIAS, version)
        challenger = version
    client.set_model_version_tag(cfg.model_name, version, "fraude_deployed_at", now)
    client.set_model_version_tag(cfg.model_name, version, "fraude_deployed_by", user)

elif action == "promote":
    if challenger is None:
        raise Exception("No hay Challenger para promover.")
    client.set_registered_model_alias(cfg.model_name, CHAMPION_ALIAS, challenger)
    delete_alias(CHALLENGER_ALIAS)
    client.set_model_version_tag(cfg.model_name, challenger, "fraude_promoted_at", now)
    client.set_model_version_tag(cfg.model_name, challenger, "fraude_promoted_by", user)
    if champion:
        client.set_model_version_tag(cfg.model_name, champion, "fraude_retired_at", now)
    champion, challenger = challenger, None

elif action == "rollback":
    if challenger is None:
        print("No hay Challenger: el endpoint ya sirve solo al Champion.")
    else:
        client.set_model_version_tag(cfg.model_name, challenger, "fraude_estado_validacion", "ROLLED_BACK")
        client.set_model_version_tag(cfg.model_name, challenger, "fraude_rolled_back_by", user)
        delete_alias(CHALLENGER_ALIAS)
        challenger = None

print(f"Después -> Champion: {champion} | Challenger: {challenger}")

# COMMAND ----------

# MAGIC %md ## Actualizar el endpoint de Model Serving
# MAGIC Endpoint `fraud-detector-<ambiente>` (con el sufijo del usuario si el catálogo es el suyo, p.ej. en Vocareum) con *scale-to-zero*. La primera creación puede tardar ~15-20 min.

# COMMAND ----------

plan = plan_traffic(champion, challenger, canary_pct)
for sv in plan:
    print(f"  {sv.name}: v{sv.version} -> {sv.traffic}%")

if dbutils.widgets.get("deploy_endpoint") == "true":
    endpoint = deploy_endpoint(w, cfg.endpoint_name, cfg.model_name, plan,
                               workload_size=dbutils.widgets.get("workload_size"))
    print(f"Endpoint {cfg.endpoint_name}: {endpoint.state}")
    try:
        enable_inference_table(w, cfg.endpoint_name, cfg.catalog, cfg.schema)
        print("Inference table del AI Gateway habilitada.")
    except Exception as e:
        print(f"Aviso: no se pudo habilitar la inference table ({e}).")
else:
    print("deploy_endpoint=false: solo se actualizaron los aliases.")

# COMMAND ----------

# MAGIC %md ## Probar el endpoint
# MAGIC Solo se envían llaves y datos de la transacción; los features vienen del online store.

# COMMAND ----------

if dbutils.widgets.get("deploy_endpoint") == "true":
    sample = [
        {"card_id": "C000123", "merchant_id": "M00042", "amount": 4_500_000.0, "channel": "online",
         "is_international": 1, "hour_of_day": 3},
        {"card_id": "C000456", "merchant_id": "M00007", "amount": 85_000.0, "channel": "pos",
         "is_international": 0, "hour_of_day": 14},
    ]
    response = w.serving_endpoints.query(name=cfg.endpoint_name, dataframe_records=sample)
    print(response.predictions)
