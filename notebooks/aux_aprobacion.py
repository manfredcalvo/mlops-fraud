# Databricks notebook source
# MAGIC %md
# MAGIC # Auxiliar · Aprobación humana (tarea `Approval_Check` del deployment job)
# MAGIC
# MAGIC **Módulo M-04 / M-08** — *Human in the loop* para Riesgo de Modelos.
# MAGIC
# MAGIC Esta tarea **falla** hasta que alguien con permisos apruebe la versión:
# MAGIC 1. Abra el modelo en **Catalog Explorer → Models → `fraud_detector` → versión**.
# MAGIC 2. En la sección del deployment job, presione **Approve** (crea el tag `Approval_Check = Approved` en la versión).
# MAGIC    Alternativa: agregar manualmente el tag `Approval_Check` con valor `Approved`.
# MAGIC 3. En el run del job, use **Repair run** para re-ejecutar desde esta tarea.
# MAGIC
# MAGIC La aprobación queda registrada (quién y cuándo) en los tags de la versión y en los audit logs → evidencia para auditoría.

# COMMAND ----------

dbutils.widgets.text("model_name", "fraud_detector", "Modelo (corto, o nombre completo de UC)")
dbutils.widgets.text("model_version", "", "Versión")
dbutils.widgets.text("approval_tag_name", "Approval_Check", "Nombre del tag de aprobación")

# COMMAND ----------

import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.getcwd(), "..", "src")))

from mlflow import MlflowClient

from fraud_mlops.config import config_from_widgets

client = MlflowClient(registry_uri="databricks-uc")
model_name = config_from_widgets(dbutils).model_name  # nombre completo (deriva el catálogo si hace falta)
model_version = dbutils.widgets.get("model_version").strip()
if not model_version:  # p.ej. un "repair run" sin parámetros: se usa la versión validada (@Challenger)
    model_version = client.get_model_version_by_alias(model_name, "Challenger").version
tag_name = dbutils.widgets.get("approval_tag_name")

tags = client.get_model_version(model_name, model_version).tags
approval = next((v for k, v in tags.items() if k.lower() == tag_name.lower()), None)

if tags.get("fraude_estado_validacion") != "PASSED":
    raise Exception(f"La versión {model_version} no tiene fraude_estado_validacion=PASSED; no se puede aprobar.")
if approval is None:
    raise Exception(
        f"La versión {model_version} de {model_name} aún no está aprobada. "
        f"Apruébela en la UI (o agregue el tag '{tag_name}' = 'Approved') y luego haga 'Repair run'."
    )
if approval.lower() != "approved":
    raise Exception(f"La versión {model_version} fue marcada como '{approval}': no se despliega.")
print(f"✅ Versión {model_version} aprobada para despliegue.")
