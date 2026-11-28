# Configuración de Azure DevOps (demo del instructor)

Los participantes **no** configuran Azure DevOps; esta guía es para el instructor (o para replicar el patrón en su organización).

## Flujo

| Evento | Pipeline | Qué hace |
|---|---|---|
| PR hacia `main` | `.azure/devops-pipelines/ci-pr.yml` | Lint + pruebas unitarias (Spark local) + `bundle validate -t staging` |
| Merge a `main` | `.azure/devops-pipelines/cd-staging.yml` | `bundle deploy -t staging` + ejecuta `data_setup`, `feature_engineering`, `model_training` (pruebas de integración) |
| Merge de un **PR `main → release`** | `.azure/devops-pipelines/cd-prod.yml` | Verifica que `release` solo tenga código de `main` → aprobación en el environment `databricks-prod` → `bundle deploy -t prod` + entrenamiento en prod |

Ramas: solo dos ramas permanentes, `main` (código validado en staging) y `release` (código en producción). **No hay ramas por ambiente** (`dev`, `stage`, `prod`): los ambientes son *targets* del bundle. Promover a producción es un **PR `main → release`**, que queda como registro auditable de qué se promovió, quién lo aprobó y cuándo.

Controles:

| Control | Dónde | Qué aprueba |
|---|---|---|
| Revisión de código | PR a `main` (branch policy + CI) | El cambio |
| **Promoción a producción** | **PR `main → release`** (branch policy de `release`) | Que esos commits, ya probados en staging, pasen a prod |
| Despliegue | Environment `databricks-prod` (approval check) | El momento del despliegue (p.ej. ventana de cambios) |
| Modelo | Unity Catalog, tarea `Approval_Check` del deployment job | Cada versión del modelo entrenada en prod |

## 1. Service principal en Databricks

1. **Settings → Identity and access → Service principals → Add** (por ejemplo `sp-ado-mlops`). Anote el **Application ID**.
2. En el service principal: **Secrets → Generate secret** (OAuth M2M). Guarde el *client secret*.
3. Permisos en Unity Catalog y en el online store (o use el script):
   ```bash
   pip install databricks-sdk
   python scripts/instructor/setup_workspace.py --profile <perfil> --catalog <catálogo> --sp-application-id <APPLICATION_ID>
   ```
   El script otorga `USE CATALOG`, los privilegios de los esquemas `stage` y `prod`, y **CAN_USE** sobre el online store `fraud-online-store` (proyecto Lakebase). Sin este último, `feature_engineering` falla al publicar con `PermissionDenied: ... 'Can Use' or 'Can Manage' for Database project`. El store lo crea el notebook 02 en la primera ejecución de dev: si aún no existe, ejecute el script de nuevo después. Manualmente: **Compute → Lakebase → fraud-online-store → Permissions** → agregue el SP con *Can use*.
4. Asegúrese de que el SP tenga el entitlement **Workspace access** y pueda usar cómputo serverless.

> Recomendado en producción: un SP por ambiente (staging / prod), y federación de identidad (workload identity) en lugar de secretos.

## 2. Variable groups (Pipelines → Library)

Cree dos grupos, `databricks-staging` y `databricks-prod`, con:

| Variable | Valor | Secreta |
|---|---|---|
| `DATABRICKS_HOST` | `https://<workspace>.cloud.databricks.com` | no |
| `DATABRICKS_CLIENT_ID` | Application ID del SP | no |
| `DATABRICKS_CLIENT_SECRET` | Secret OAuth del SP | **sí** |
| `BUNDLE_CATALOG` | Catálogo de Unity Catalog, p.ej. `<catálogo_demo>` (sin ella, el catálogo se derivaría del usuario del service principal y fallaría) | no |

Las variables secretas no se exponen automáticamente: los pipelines las mapean en `env:` (ver `templates/bundle-deploy.yml`). `BUNDLE_CATALOG` también se mapea explícitamente a `BUNDLE_VAR_catalog`, porque Azure DevOps expone las variables en mayúsculas y el CLI espera ese nombre exacto. **Si falta, los pipelines usan el literal `$(BUNDLE_CATALOG)` como catálogo y fallan**: créela antes de mergear (el script de la sección 5b la agrega).

## 3. Environments (Pipelines → Environments)

- `databricks-staging`: sin checks.
- `databricks-prod`: **Approvals and checks → Approvals** → agregue a los aprobadores (p.ej. equipo de plataforma / riesgo de modelos).

## 4. Pipelines

**Pipelines → New pipeline → Azure Repos Git → Existing Azure Pipelines YAML file** y cree tres pipelines:

| Nombre sugerido | Archivo |
|---|---|
| `fraud-mlops-ci` | `/.azure/devops-pipelines/ci-pr.yml` |
| `fraud-mlops-cd-staging` | `/.azure/devops-pipelines/cd-staging.yml` |
| `fraud-mlops-cd-prod` | `/.azure/devops-pipelines/cd-prod.yml` |

La primera ejecución pedirá **autorizar** el uso de los variable groups y environments.

## 5. Ramas y branch policies

Cree la rama `release` a partir de `main` (**Repos → Branches → New branch**, *Based on*: `main`).

**`main`** (**Repos → Branches → main → Branch policies**):
- Require a minimum number of reviewers: 1.
- **Build validation** → pipeline `fraud-mlops-ci` (obligatorio).

**`release`** (**Repos → Branches → release → Branch policies**):
- Require a minimum number of reviewers: 2 (p.ej. plataforma + riesgo de modelos), sin auto-aprobación del autor.
- **Check for linked work items**: obligatorio (ticket de cambio).
- **Limit merge types**: solo **Rebase and fast-forward**. Así `release` apunta exactamente a los commits de `main` que ya pasaron por staging.
- **Security** de la rama: sin *Contribute* directo (solo vía PR) y sin *Force push*.

El pipeline `cd-prod` además verifica que `release` no tenga cambios fuera de `main`; si alguien hace un commit directo, el despliegue falla antes de pedir aprobación.

**Hotfix en producción**: se corrige en `main` (feature branch + PR) y se promueve de nuevo con un PR `main → release`. Nunca se edita `release` directamente.

## 5b. Automatizar la configuración (opcional)

Las branch policies, los approvals de environments y los permisos de recursos **no se pueden definir en el YAML** de los pipelines. El script `scripts/instructor/setup_azure_devops.sh` los configura con la Azure DevOps CLI (idempotente: crea lo que falta y omite lo que ya existe):

```bash
az login --allow-no-subscriptions            # cuenta con permisos de Project Administrator
DRY_RUN=1 ./scripts/instructor/setup_azure_devops.sh   # solo muestra qué haría
./scripts/instructor/setup_azure_devops.sh
```

Configura pipelines, environments (+ approval en prod), variable groups (si no existen), permisos de los pipelines sobre variable groups y environments, y las branch policies de `main` y `release`. Variables útiles: `CREATE_RELEASE_BRANCH=1`, `MAIN_MIN_REVIEWERS`, `RELEASE_MIN_REVIEWERS` y `ALLOW_SELF_APPROVAL=true` (solo para una demo con una sola persona). Para un equipo grande, la alternativa es Terraform con el provider `microsoft/azuredevops`.

## 5c. Agente self-hosted (workspaces con IP access lists)

Si el workspace de Databricks tiene **IP access lists** (habitual en workspaces corporativos), los agentes Microsoft-hosted (`ubuntu-latest`) no pueden autenticarse: sus IPs cambian y no están permitidas. El síntoma es:

```
Error: failed during request visitor: default auth: cannot configure default credentials ...
```

Solución: un **agente self-hosted** con IP de salida fija, permitida en el workspace.

1. **VM** (Ubuntu 22.04/24.04) con **IP pública estática** o NAT Gateway. Software: `git curl unzip python3 python3-venv openjdk-17-jre-headless`.
2. **Pool**: *Project settings → Agent pools → Add pool* (self-hosted, p.ej. `mlops-fraud`) → *New agent* → en la VM `./config.sh` y `sudo ./svc.sh install && sudo ./svc.sh start`. El agente debe aparecer **Online**.
3. **Permisos del pool** para los 3 pipelines (*Security → Pipeline permissions*).
4. **Databricks**: agregue la IP de la VM en una IP access list adicional (no modifique listas administradas):
   ```bash
   databricks ip-access-lists create --json '{"label": "ado-self-hosted-agent", "list_type": "ALLOW", "ip_addresses": ["<IP_VM>/32"]}'
   ```

Los pipelines tienen el parámetro **`agentPool`** (`mlops-fraud` por defecto, o `ubuntu-latest`), que se puede cambiar en *Run pipeline*. Cada ejecución imprime la **IP pública del agente** (paso *IP pública del agente*) y usa `DATABRICKS_AUTH_TYPE=oauth-m2m`, para que un fallo de autenticación muestre el error real (IP bloqueada, secret inválido, etc.).

## 6. Repositorio en GitHub en lugar de Azure Repos

Los mismos YAML funcionan; cree los pipelines seleccionando **GitHub** como origen. Los triggers `pr:` aplican para PRs de GitHub.

## Guion de la demo (≈20 min)

1. Cree una rama `feature/nuevo-feature` y haga un cambio pequeño (p.ej. `n_trials` o un umbral en `resources/model_deployment.job.yml`).
2. Abra un PR → muestre el pipeline **CI**: pruebas unitarias publicadas y `bundle validate`.
3. Complete el PR → **CD staging**: deploy, jobs ejecutándose en `<catálogo>.stage`, nueva versión del modelo en `<catálogo>.stage.fraud_detector` con el tag `git_sha` = commit del merge.
4. Muestre el deployment job de staging esperando aprobación.
5. Abra un **PR `main → release`** → muestre la branch policy (aprobadores, work item, solo fast-forward) → complete el PR → **CD prod**: `verify_release` OK → se detiene en la aprobación del environment → apruebe → deploy en `prod`.
6. Cierre con la trazabilidad: commit → pipeline → job → versión del modelo → aprobación → endpoint (notebook 09).
