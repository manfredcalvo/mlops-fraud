# MLOps en Databricks · Detección de fraude (Workshop)

Proyecto de referencia para el workshop **MLOps Piloto** (módulos M-01 a M-08). Implementa de punta a punta el
[flujo MLOps recomendado por Databricks](https://docs.databricks.com/aws/en/machine-learning/mlops/mlops-workflow)
para un modelo de **detección de fraude en transacciones con tarjeta**:

- **Deploy code, not models**: el mismo código (Declarative Automation Bundle) se despliega en `dev → stage → prod`; cada ambiente entrena, valida y despliega su propio modelo.
- **Feature Store** en Unity Catalog con *point-in-time joins* y **online store** (Lakebase); notebook opcional con **Feature Views** (features declarativos, Public Preview).
- **MLflow 3**: tracking, optimización de hiperparámetros, evaluación y **Model Registry en UC** con aliases `Champion` / `Challenger`.
- **MLflow deployment job**: evaluación → **aprobación humana** → despliegue, disparado automáticamente con cada versión nueva.
- **Model Serving** con despliegue **canary** (90/10), promoción y rollback sin downtime + inference tables.
- **Inferencia batch y streaming** usando siempre `@Champion`.
- **Monitoreo** (Lakehouse Monitoring) con **reentrenamiento automático** por drift.
- **Gobierno**: linaje, tags de validación/aprobación, commit de Git y audit logs → paquete de evidencia para auditoría.
- **CI/CD con Azure DevOps** (demostrado por el instructor).

## Arquitectura

![Arquitectura de la solución](docs/diagrams/arquitectura_mlops.png)

> Editable: [`docs/diagrams/arquitectura_mlops.drawio`](docs/diagrams/arquitectura_mlops.drawio) (draw.io / diagrams.net; Lucidchart: *File → Import*). También en [SVG](docs/diagrams/arquitectura_mlops.svg) para presentaciones.

**Ambientes y CI/CD.** El mismo bundle se despliega en los tres ambientes; solo cambian el esquema y quién despliega.

```mermaid
flowchart LR
  subgraph ADO[Azure DevOps · demo del instructor]
    direction LR
    FB[feature branch] --> PR[PR a main<br/>CI: lint + pytest + bundle validate]
    PR --> MAIN[merge a main] --> CDS[cd-staging<br/>deploy + pruebas de integración]
    MAIN -.-> REL[PR main → release<br/>revisores + work item]
    REL --> CDP[cd-prod<br/>verify_release → aprobación → deploy]
  end

  subgraph LAB[Participantes · Vocareum]
    UI[Git folder desde GitHub<br/>panel Deployments → Deploy]
  end

  subgraph DBX[Databricks · Unity Catalog]
    direction TB
    DEV[(dev)]:::env
    STG[(stage)]:::env
    PRD[(prod)]:::env
  end

  UI -- "target dev<br/>catálogo del participante" --> DEV
  CDS -- "target staging<br/>service principal" --> STG
  CDP -- "target prod<br/>service principal" --> PRD

  classDef env fill:#eef,stroke:#447
```

> Catálogo: en el laboratorio se deriva del usuario (`labuser123_456@vocareum.com` → `labuser123_456_vocareum_com`) y el online store y el endpoint llevan su sufijo; en Azure DevOps es el catálogo compartido del instructor (variable `BUNDLE_CATALOG`).

**Ciclo de vida del modelo** (igual en cada ambiente):

```mermaid
flowchart LR
  T[(transactions)] --> FE[02 feature engineering<br/>card_features · merchant_features]
  FE --> OS[(Online store<br/>Lakebase)]
  FE --> TR[03 entrenamiento<br/>MLflow 3 + Optuna]
  TR -->|nueva versión| UC[(Unity Catalog<br/>fraud_detector · model card · linaje)]
  UC --> DJ

  subgraph DJ[MLflow deployment job]
    EV[04 evaluación<br/>@Challenger] --> AP{{Approval_Check<br/>aprobación humana}} --> DP[05 despliegue canary]
  end

  DP --> EP[Model Serving<br/>fraud-detector-ENV · Champion 90 % / Challenger 10 %]
  OS -. lookup de features .-> EP
  EP --> IT[(inference tables<br/>AI Gateway)]
  PROMO[job promoción / rollback] -->|Challenger → Champion| EP

  T --> BI[06 batch @Champion] --> P[(fraud_predictions)]
  T --> ST[07 streaming @Champion]
  P --> MON[08 monitoreo<br/>drift vs. baseline]
  MON -->|drift_detected| TR
  UC --> AUD[09 gobierno<br/>evidencia para auditoría]
```

## Ambientes del laboratorio

| Target del bundle | Catálogo | Esquema | Quién despliega |
|---|---|---|---|
| `dev` (por defecto) | el del participante* | `dev` | Cada participante |
| `staging` | el del participante* | `stage` | Azure DevOps (o el participante, para simular CI/CD) |
| `prod` | el del participante* | `prod` | Azure DevOps con aprobación (o el participante, para simular) |

> \* Si no se indica el catálogo, cada notebook lo deriva del usuario que ejecuta, igual que Vocareum: `labuser123_456@vocareum.com` → `labuser123_456_vocareum_com`. Así el bundle se despliega desde la UI del workspace sin pasar variables. En ese caso el online store y el endpoint (únicos por workspace) llevan el sufijo del usuario (`labuser123-456`), para que varios participantes puedan compartir un workspace. Azure DevOps usa el catálogo del workspace de demo con la variable `BUNDLE_CATALOG` de sus variable groups.
>
> En una implementación real los ambientes serían catálogos y/o workspaces separados. Solo cambian las variables `catalog` y `schema` en `databricks.yml`.

## Estructura

```
databricks.yml              # bundle: variables y targets dev / staging / prod
resources/*.job.yml         # jobs: setup, features, entrenamiento, deployment job, promoción, batch, monitoreo
notebooks/                  # notebooks del laboratorio (00 → 09) + auxiliares
src/fraud_mlops/            # lógica reutilizable y probada (features, validación, serving, datos)
tests/unit/                 # pruebas unitarias (se ejecutan en CI)
.azure/devops-pipelines/    # pipelines de Azure DevOps (CI PR, CD staging, CD prod)
scripts/instructor/         # preparación del workspace del instructor
docs/                       # guía del laboratorio, guía del instructor, setup de Azure DevOps
```

## Inicio rápido

1. **Workspace → Create → Git folder** con la URL de este repositorio.
2. Siga la [guía del laboratorio](docs/guia_laboratorio.md).

Despliegue del bundle sin terminal: abra `databricks.yml` → panel **Deployments** → target `dev` → **Deploy**, y ejecute los jobs desde **Bundle resources** (▶).

O desde una terminal (web terminal del workspace o local con el CLI configurado):

```bash
# export BUNDLE_VAR_catalog=<catálogo>   # opcional: por defecto, el catálogo derivado del usuario (Vocareum)
databricks bundle validate -t dev
databricks bundle deploy -t dev
databricks bundle run -t dev data_setup
databricks bundle run -t dev feature_engineering
databricks bundle run -t dev model_training      # dispara el deployment job automáticamente
```

## Pruebas locales

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements-dev.txt
pytest          # las pruebas de Spark se omiten si no hay Java local
```

## Documentación

- [Guía del laboratorio](docs/guia_laboratorio.md) — paso a paso para participantes
- [Guía del instructor](docs/guia_instructor.md) — preparación, tiempos, guion de la demo de CI/CD
- [Setup de Azure DevOps](docs/azure_devops_setup.md) — service principal, variable groups, environments y branch policies
