# Guía del instructor

## Antes del workshop

| Cuándo | Tarea |
|---|---|
| 1 semana antes | Validar en un ambiente Vocareum de prueba: serverless habilitado, Feature Store online (Lakebase), Model Serving y Lakehouse Monitoring disponibles; acceso a `system.access` (opcional). |
| 1 semana antes | Configurar Azure DevOps en su workspace de demo ([azure_devops_setup.md](azure_devops_setup.md)) y ejecutar el pipeline completo una vez. |
| 1 día antes | En el workspace de demo, ejecutar `data_setup`, `feature_engineering`, `model_training` y aprobar una versión en `dev`, `stage` y `prod`, para tener el endpoint ya creado (tarda 15-20 min). |
| 1 día antes | Publicar el repositorio (URL accesible desde Vocareum) para los Git folders. |
| Día del workshop | Verificar que cada participante ve su catálogo (`labuser…_vocareum_com`) con los esquemas `dev`, `stage` y `prod`. |

## Agenda sugerida (≈4 h)

| Bloque | Labs | Módulos | Tiempo |
|---|---|---|---|
| Introducción + arquitectura MLOps | — (presentación) | M-01, M-05 | 20 min |
| Datos y features | Lab 0, Lab 1 (+ Lab 1b opcional: Feature Views) | M-01, M-03 | 40-60 min |
| Experimentación y registro | Lab 2, Lab 3 | M-02, M-04 | 50 min |
| Serving e inferencia | Lab 4, Lab 5 | M-06, M-07 | 45 min |
| *Pausa* | | | 15 min |
| Bundles + deployment job | Lab 6, Lab 7 | M-04, M-05 | 50 min |
| **Demo CI/CD Azure DevOps** (instructor) | — | M-05 | 20 min |
| Monitoreo + gobierno | Lab 8, Lab 9 | M-08 | 35 min |

Tip: lance el Lab 4 (creación del endpoint) **antes** del Lab 5 para aprovechar la espera de ~15-20 min.

## Mensajes clave por bloque

- **Deploy code, not models**: el modelo de prod se entrena en prod, con datos de prod, a partir del código revisado. El bundle es el mismo; solo cambian las variables (`schema`).
- **Aliases, no stages**: `Champion` / `Challenger` desacoplan el despliegue de los consumidores; batch, streaming y serving apuntan al alias.
- **Validación automática + aprobación humana**: el deployment job es el *gate* que pide Riesgo de Modelos; la aprobación queda auditada.
- **Canary**: 10 % del tráfico al Challenger, promoción o rollback sin downtime (brecha #5).
- **Feature Store**: una sola definición de features para entrenamiento, batch y tiempo real (brecha #4).
- **Escala a N modelos**: el bundle es una plantilla parametrizable; incorporar un modelo nuevo = nuevo set de variables / carpeta (base para MLOps Stacks en el CoE).

## Problemas conocidos

| Problema | Acción |
|---|---|
| Online store tarda en crearse | Es normal la primera vez (~5-10 min); el notebook espera hasta 20 min. |
| Endpoint en `UPDATE_FAILED` | Revisar que existan las tablas `*_online`; volver a ejecutar `05_despliegue`. |
| El monitor no muestra drift al primer intento | El notebook 08 compara contra el baseline (`fraud_predictions_baseline`, primera semana de predicciones) con PSI/Jensen-Shannon; si aún no hay métricas usa un check de respaldo. |
| Sin acceso a system tables | El notebook 09 lo indica y continúa; mostrar desde el workspace de demo. |
| Feature Views no habilitado | El Lab 1b es opcional; muéstrelo desde el workspace de demo. |
| Cuotas de serving en Vocareum | Usar `deploy_endpoint=false` en el deployment job para solo mover aliases. |

## Limpieza

`notebooks/99_limpieza` por esquema y `databricks bundle destroy -t dev|staging|prod`.
