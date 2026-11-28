# Guía del laboratorio · MLOps de detección de fraude

**Ambiente**: su catálogo de Vocareum (se llama como su usuario: `labuser123_456@vocareum.com` → `labuser123_456_vocareum_com`), con los esquemas `dev`, `stage` y `prod`.
**Cómputo**: serverless (no hay que crear clusters).
**Duración estimada**: 3-4 horas.

> Convención: todos los notebooks tienen widgets `catalog` (vacío = **su catálogo**, derivado de su usuario) y `schema` (= `dev`). Cámbielos solo cuando la guía lo indique.
>
> El online store y el endpoint de serving son únicos por workspace, así que llevan **su sufijo de usuario** (`labuser123_456@vocareum.com` → `labuser123-456`): `fraud-online-store-<sufijo>` y `fraud-detector-dev-<sufijo>`. Cada notebook imprime al inicio el catálogo, el online store y el endpoint que usa.

---

## Lab 0 · Preparación (M-01) — 15 min

1. **Workspace → Create → Git folder** y pegue la URL del repositorio.
2. Abra `notebooks/00_setup_y_datos` y presione **Run all** (cómputo: *Serverless*).
3. Revise las tablas creadas en **Catalog → `<su catálogo>` → dev**: `cards`, `merchants`, `transactions`.
4. Opcional: `notebooks/01_exploracion` para entender los datos (desbalance ~1.5 %, señales de fraude).

✅ **Checkpoint**: `SELECT count(*) FROM <su catálogo>.dev.transactions` devuelve ~297 mil filas.

## Lab 1 · Feature Store offline + online (M-03) — 25 min

1. Ejecute `notebooks/02_feature_engineering`.
2. En **Catalog Explorer**, abra `card_features`:
   - Pestaña **Overview**: llave primaria `card_id, feature_ts` (serie de tiempo).
   - Pestaña **Lineage**: viene de `transactions`.
3. Verifique las tablas online `card_features_online` y `merchant_features_online` (la primera creación del online store tarda ~5-10 min).

💬 **Para discutir**: ¿por qué `feature_ts` es el día *siguiente*? (pista: *point-in-time* y fuga de información).

### Lab 1b · (Opcional) Feature Views — 20 min

Requiere el preview **Feature Views** habilitado en el workspace (página *Previews*).

1. Ejecute `notebooks/02b_feature_views`: declara los mismos features de la tarjeta (prefijo `fv_`) sin escribir funciones de ventana.
2. Compare las métricas del modelo de comparación con el `Champion` (tabla al final del notebook).
3. Opcional: `materialize = true` crea el pipeline que materializa a Delta y a Lakebase.

💬 **Para discutir**: ¿cuándo conviene declarar features (Feature Views) y cuándo calcularlos con código (feature tables)?

## Lab 2 · Entrenamiento con MLflow 3 (M-02) — 30 min

1. Ejecute `notebooks/03_entrenamiento` (deje `deployment_job_id` vacío por ahora).
2. Abra el **experimento** (`/Users/<usted>/fraud_mlops_dev`):
   - Compare los runs `trial_*` (seleccione varios → **Compare**). ¿Qué hiperparámetros importan?
   - En el run `best_model`: métricas `test_*`, artefactos de evaluación (matriz de confusión), tag `git_sha`.
3. En **Catalog → Models → `fraud_detector`**: versión 1, descripción (model card) y tags.

✅ **Checkpoint**: existe `<su catálogo>.dev.fraud_detector` versión 1.

## Lab 3 · Validación y alias Challenger (M-04) — 20 min

1. Ejecute `notebooks/04_validacion` (deje `model_version` vacío = última versión).
2. Lea el resumen de checks (`[OK]` / `[FALLA]`).
3. En la versión del modelo: alias **`@Challenger`** y tags `fraude_validation_*`.

🧪 **Experimento**: vuelva a ejecutar con `min_recall = 0.95`. ¿Qué pasa con el tag `fraude_estado_validacion`?
(Después restablezca el valor por defecto y ejecute de nuevo).

## Lab 4 · Despliegue canary en Model Serving (M-07) — 30 min

1. Ejecute `notebooks/05_despliegue` con `action = canary`.
   - Como no hay `Champion`, la versión 1 pasa a **Champion** y recibe 100 % del tráfico.
   - La creación del endpoint `fraud-detector-dev-<sufijo>` tarda ~15-20 min: mientras tanto continúe con el Lab 5.
2. Cuando esté listo: **Serving → fraud-detector-dev-<sufijo> → Query endpoint** y envíe:
   ```json
   {"dataframe_records": [{"card_id": "C000123", "merchant_id": "M00042", "amount": 4500000,
     "channel": "online", "is_international": 1, "hour_of_day": 3}]}
   ```
   Observe que **no** se envían los features de la tarjeta: el endpoint los busca en el online store.

## Lab 5 · Inferencia batch y streaming (M-06) — 20 min

1. Ejecute `notebooks/06_inferencia_batch` → tabla `fraud_predictions` (usa `@Champion`).
2. (Opcional) Streaming:
   1. Ejecute `notebooks/07_inferencia_streaming` (la primera vez procesa la llegada más reciente).
   2. Ejecute `notebooks/aux_simular_nuevas_transacciones`.
   3. Vuelva a ejecutar `07` → solo se procesan las transacciones nuevas.

## Lab 6 · Todo como código: Declarative Automation Bundles (M-05) — 30 min

Todo se hace desde la **UI del workspace**: no se necesita terminal ni instalar el CLI.

1. Abra `databricks.yml` en la carpeta del repo: el workspace la reconoce como **bundle**.
   - Revise `variables` (`catalog` vacío = su catálogo, `schema = dev`) y `targets` (`dev`, `staging`, `prod`).
   - Revise un job en `resources/`, p.ej. `model_training.job.yml`: el mismo notebook del Lab 2, ahora como código.
2. Abra el panel **Deployments** (ícono 🚀 a la izquierda) → target **`dev`** → **Deploy** → confirme.
   El resultado aparece en **Project output**, y los recursos en **Bundle resources**.
3. En **Jobs & Pipelines** aparecen los jobs `[dev <usuario>] [fraude-dev] ...`.
4. En **Bundle resources**, presione ▶ junto a **`model_training`**.
   Este job vincula el modelo al **deployment job**; la nueva versión (v2) lo dispara automáticamente.

💬 **Para discutir**: ¿qué cambia entre `dev` y `staging` en `databricks.yml`? (pista: solo variables y el modo: *deploy code, not models*).

> **Con terminal (opcional)**: si tiene la web terminal o el CLI local, desde la carpeta del repo:
> `databricks bundle validate -t dev`, `databricks bundle deploy -t dev`, `databricks bundle run -t dev model_training`.

## Lab 7 · Deployment job con aprobación + canary + promoción (M-04 / M-07) — 30 min

1. En **Jobs & Pipelines → `[fraude-dev] 03 - deployment job`** verá un run para la versión 2:
   - `evaluation` ✅ → `Approval_Check` ❌ (*esperando aprobación*).
2. Apruebe: **Catalog → fraud_detector → versión 2 → Approve** (o agregue el tag `Approval_Check = Approved`).
3. En el run del deployment job: **Repair run** → `Approval_Check` y `deployment` se ejecutan.
4. El endpoint ahora sirve **Champion v1 (90 %) / Challenger v2 (10 %)**. Revíselo en **Serving → fraud-detector-dev-<sufijo>**.
5. Promueva: en **Bundle resources**, ▶ junto a **`model_promotion`** → v2 pasa a **Champion** con 100 %.
   - Rollback: **Jobs & Pipelines → `[fraude-dev] 04 - promoción / rollback`** → **Run now with different parameters** → `action = rollback`.

💬 **Para discutir**: la inferencia batch sigue usando v1 hasta la promoción. ¿Por qué es útil desacoplar despliegue e inferencia?

## Lab 8 · Monitoreo, drift y reentrenamiento automático — 25 min

1. Ejecute el job de inferencia (simula un día normal): en **Bundle resources**, ▶ junto a **`batch_inference`**.
   Este job: simula datos nuevos → actualiza features → scoring batch → **monitoreo**.
2. Ahora con drift: **Jobs & Pipelines → `[fraude-dev] 05 - inferencia batch`** → **Run now with different parameters** → `inject_drift = true`.
3. En el run del job `monitoring`: `drift_detected = true` → la tarea `retrain` dispara el entrenamiento → nueva versión → deployment job (vuelve al Lab 7).
4. Revise el **dashboard** del monitor: **Catalog → fraud_predictions → Quality**.

## Lab 9 · Gobierno y evidencia para auditoría (M-08) — 15 min

1. Ejecute `notebooks/09_gobierno_linaje` → tabla `audit_model_evidence`.
2. Responda con la evidencia: ¿quién entrenó la versión en producción? ¿quién la aprobó? ¿con qué commit? ¿con qué datos?
3. **Catalog → fraud_detector → Lineage**: tablas → features → modelo → endpoint.

## Lab 10 · (Opcional) Simular el CI/CD: promover el código a stage y prod

El instructor muestra esto con Azure DevOps. Usted puede reproducir lo que hace el pipeline:

1. Panel **Deployments** → target **`staging`** → **Deploy**.
2. En **Bundle resources**, ejecute en orden ▶ `data_setup` → `feature_engineering` → `model_training`.

Observe que en `<su catálogo>.stage` se entrena **otro** modelo con el **mismo código** → *deploy code, not models*.
Con target `staging` (modo *production*) el editor no permite modificar los recursos desplegados: los cambios entran por código.

## Limpieza

Ejecute `notebooks/99_limpieza` (en cada esquema que usó) y, en el panel **Deployments**, elimine el despliegue de cada target (o `databricks bundle destroy -t dev` desde una terminal).

---

### Problemas frecuentes

| Síntoma | Solución |
|---|---|
| No aparece el panel **Deployments** | La carpeta debe tener `databricks.yml` en la raíz (y ser un Git folder). Alternativa: ejecute los notebooks uno por uno (ver abajo). |
| `Catalog '...' not found` | El catálogo se deriva de su usuario: compare el catálogo impreso por el notebook con el que ve en **Catalog**. Si es distinto, escríbalo en el widget `catalog` (o en `variables.catalog` de `databricks.yml` para los jobs). |
| `ModuleNotFoundError: fraud_mlops` | El notebook debe ejecutarse desde la carpeta `notebooks/` del repo (usa `../src`). |
| El endpoint falla al crearse | Verifique que `card_features_online` y `merchant_features_online` existan (Lab 1). |
| `Approval_Check` falla | Es lo esperado hasta aprobar la versión; luego use **Repair run**. |
| `vs_champion` falla | La versión nueva es peor que el Champion en los mismos datos: el proceso la bloquea correctamente. |
| El refresh del monitor tarda | La primera ejecución puede tardar varios minutos. |
| `02b_feature_views` falla al importar `entities` o registrar | El preview Feature Views no está habilitado o la versión de `databricks-feature-engineering` es < 0.16. Es opcional: continúe con el Lab 2. |

### Sin bundle: notebooks uno por uno

Si no puede desplegar el bundle, los Labs 6 a 8 se pueden hacer ejecutando los notebooks a mano (se pierde la automatización de los jobs: el *deployment job* y el reentrenamiento por drift):

| Lab | Notebooks (en orden) | Widgets |
|---|---|---|
| 6 | `03_entrenamiento` → `04_validacion` | — (crea v2 y la marca `@Challenger`) |
| 7 | Apruebe v2 en UC (tag `Approval_Check = Approved`) → `aux_aprobacion` → `05_despliegue` | `action = canary`, luego `promote` (o `rollback`) |
| 8 | `aux_simular_nuevas_transacciones` → `02_feature_engineering` → `06_inferencia_batch` → `08_monitoreo` | `inject_drift = true` en el primero; si `08` reporta drift, ejecute `03_entrenamiento` (reentrenamiento) |
| 10 | `00` → `02` → `03` → `04` | `schema = stage` |
