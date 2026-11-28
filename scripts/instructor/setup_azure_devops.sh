#!/usr/bin/env bash
# =============================================================================
# Configuración de Azure DevOps "como código" para el proyecto MLOps de fraude.
#
# Lo que NO se puede definir en el YAML de los pipelines (branch policies,
# approvals de environments, permisos de recursos) se configura aquí con la
# Azure DevOps CLI. El script es idempotente: crea lo que falta y omite lo que
# ya existe, así que se puede ejecutar varias veces.
#
# Qué configura:
#   1. Pipelines: fraud-mlops-ci / -cd-staging / -cd-prod (desde los YAML del repo).
#   2. Environments: databricks-staging y databricks-prod (+ approval en prod).
#   3. Variable groups: databricks-staging y databricks-prod (si no existen).
#   4. Permisos: qué pipeline puede usar cada variable group / environment.
#   5. Branch policies de main: CI obligatorio en cada PR + 1 revisor.
#   6. Branch policies de release: 2 revisores, work item obligatorio y solo
#      "Rebase and fast-forward" (si la rama release existe).
#
# Qué NO configura (hágalo en la UI):
#   - El valor del secret DATABRICKS_CLIENT_SECRET en grupos ya existentes.
#   - La seguridad de la rama release (denegar push directo / force push).
#
# Requisitos: az CLI + extensión azure-devops, y `az login --allow-no-subscriptions`
# con una cuenta con permisos de Project Administrator.
#
# Uso:
#   DRY_RUN=1 ./scripts/instructor/setup_azure_devops.sh     # solo muestra qué haría
#   ./scripts/instructor/setup_azure_devops.sh
#
# Variables (con valores por defecto):
#   ADO_ORG (obligatoria), ADO_PROJECT, ADO_REPO, PROD_APPROVER_ID (por defecto: usted)
#   CREATE_RELEASE_BRANCH=1  crea la rama release desde main si no existe
#   MAIN_MIN_REVIEWERS (1), RELEASE_MIN_REVIEWERS (2)
#   ALLOW_SELF_APPROVAL=true  el voto del autor del PR cuenta (útil en una demo con una sola persona;
#                             en un equipo real déjelo en false)
#   BUNDLE_CATALOG: catálogo de Unity Catalog para staging/prod (sin él, los pipelines fallan);
#                             se agrega a los variable groups si falta
#   Solo para crear variable groups nuevos: DATABRICKS_HOST, SP_APPLICATION_ID y
#   DATABRICKS_CLIENT_SECRET (este último se lee del entorno y nunca se imprime).
# =============================================================================
set -euo pipefail

ORG="${ADO_ORG:?Defina ADO_ORG, p.ej. https://dev.azure.com/<organización>}"
PROJECT="${ADO_PROJECT:-mlops-fraud}"
REPO="${ADO_REPO:-mlops-fraud}"
DRY_RUN="${DRY_RUN:-0}"
MAIN_MIN_REVIEWERS="${MAIN_MIN_REVIEWERS:-1}"
RELEASE_MIN_REVIEWERS="${RELEASE_MIN_REVIEWERS:-2}"
ALLOW_SELF_APPROVAL="${ALLOW_SELF_APPROVAL:-false}"
BUNDLE_CATALOG="${BUNDLE_CATALOG:-}"
ADO_RESOURCE="499b84ac-1321-427f-aa17-267ca6975798"   # recurso de Azure DevOps para tokens de AAD
API="api-version=7.1-preview.1"

PIPELINES=(
  "fraud-mlops-ci:/.azure/devops-pipelines/ci-pr.yml"
  "fraud-mlops-cd-staging:/.azure/devops-pipelines/cd-staging.yml"
  "fraud-mlops-cd-prod:/.azure/devops-pipelines/cd-prod.yml"
)

AZ=(--org "$ORG" --project "$PROJECT")
log()  { printf '\n\033[1m== %s\033[0m\n' "$*"; }
ok()   { printf '   ✔ %s\n' "$*"; }
todo() { printf '   ➜ %s\n' "$*"; }
run()  { if [[ "$DRY_RUN" == "1" ]]; then todo "[dry-run] $*"; else "$@" >/dev/null; fi; }
rest() { az rest --resource "$ADO_RESOURCE" "$@"; }
# Mapas clave -> valor compatibles con bash 3.2 (macOS no tiene `declare -A`).
_key() { printf '%s__%s' "$1" "$2" | tr -c 'A-Za-z0-9_\n' '_'; }
put()  { printf -v "$(_key "$1" "$2")" '%s' "$3"; }
get()  { local k; k="$(_key "$1" "$2")"; printf '%s' "${!k:-}"; }

# ---------------------------------------------------------------------------
log "Conexión"
az devops project show "${AZ[@]}" --query name -o tsv >/dev/null
ME_ID="$(rest --url "$ORG/_apis/connectionData" --query authenticatedUser.id -o tsv)"
APPROVER_ID="${PROD_APPROVER_ID:-$ME_ID}"
REPO_ID="$(az repos show "${AZ[@]}" -r "$REPO" --query id -o tsv)"
ok "Org: $ORG | Proyecto: $PROJECT | Repo: $REPO ($REPO_ID)"
[[ "$DRY_RUN" == "1" ]] && todo "Modo DRY_RUN: no se hará ningún cambio"

# ---------------------------------------------------------------------------
log "1. Pipelines"
for entry in "${PIPELINES[@]}"; do
  name="${entry%%:*}"; yml="${entry#*:}"
  id="$(az pipelines list "${AZ[@]}" --query "[?name=='$name'].id | [0]" -o tsv)"
  if [[ -n "$id" ]]; then
    ok "$name ya existe (id $id)"
  else
    todo "Creando $name desde $yml"
    run az pipelines create "${AZ[@]}" --name "$name" --repository "$REPO" --repository-type tfsgit \
      --branch main --yml-path "$yml" --skip-first-run true
    id="$(az pipelines list "${AZ[@]}" --query "[?name=='$name'].id | [0]" -o tsv)"
  fi
  put PIPELINE "$name" "$id"
done

# ---------------------------------------------------------------------------
log "2. Environments"
for env in databricks-staging databricks-prod; do
  id="$(rest --url "$ORG/$PROJECT/_apis/distributedtask/environments?name=$env&api-version=7.1" --query "value[0].id" -o tsv)"
  if [[ -n "$id" ]]; then
    ok "$env ya existe (id $id)"
  else
    todo "Creando environment $env"
    if [[ "$DRY_RUN" != "1" ]]; then
      id="$(rest --method post --url "$ORG/$PROJECT/_apis/distributedtask/environments?api-version=7.1" \
        --body "{\"name\": \"$env\", \"description\": \"Databricks - ${env#databricks-}\"}" --query id -o tsv)"
    fi
  fi
  put ENV "$env" "$id"
done

prod_env="$(get ENV databricks-prod)"
if [[ -n "$prod_env" ]]; then
  n="$(rest --url "$ORG/$PROJECT/_apis/pipelines/checks/configurations?resourceType=environment&resourceId=$prod_env&$API" \
        --query "length(value[?type.name=='Approval'])" -o tsv)"
  if [[ "$n" != "0" ]]; then
    ok "databricks-prod ya tiene approval check"
  else
    todo "Agregando approval check a databricks-prod (aprobador: $APPROVER_ID)"
    body=$(cat <<EOF
{
  "type": {"id": "8C6F20A7-A545-4486-9777-F762FAFE0D4D", "name": "Approval"},
  "settings": {
    "approvers": [{"id": "$APPROVER_ID"}],
    "executionOrder": 1,
    "minRequiredApprovers": 0,
    "requesterCannotBeApprover": false,
    "instructions": "Aprobar el despliegue del CÓDIGO a producción (revise el PR main -> release y la ventana de cambios). El MODELO se aprueba aparte en Unity Catalog (Approval_Check).",
    "blockedApprovers": []
  },
  "resource": {"type": "environment", "id": "$prod_env", "name": "databricks-prod"},
  "timeout": 43200
}
EOF
)
    run rest --method post --url "$ORG/$PROJECT/_apis/pipelines/checks/configurations?$API" --body "$body"
  fi
fi

# ---------------------------------------------------------------------------
log "3. Variable groups"
for vg in databricks-staging databricks-prod; do
  id="$(az pipelines variable-group list "${AZ[@]}" --group-name "$vg" --query "[0].id" -o tsv)"
  if [[ -n "$id" ]]; then
    vars="$(az pipelines variable-group show "${AZ[@]}" --id "$id" --query "keys(variables)" -o tsv | tr '\n' ' ')"
    ok "$vg ya existe (id $id): $vars"
    if [[ " $vars " != *" BUNDLE_CATALOG "* && -z "$BUNDLE_CATALOG" ]]; then
      todo "$vg: falta BUNDLE_CATALOG: vuelva a ejecutar con BUNDLE_CATALOG=<catálogo>"
    elif [[ " $vars " != *" BUNDLE_CATALOG "* ]]; then
      todo "$vg: agregando BUNDLE_CATALOG=$BUNDLE_CATALOG"
      run az pipelines variable-group variable create "${AZ[@]}" --group-id "$id" --name BUNDLE_CATALOG --value "$BUNDLE_CATALOG"
    fi
  elif [[ -z "${DATABRICKS_HOST:-}" || -z "${SP_APPLICATION_ID:-}" ]]; then
    todo "$vg no existe: defina DATABRICKS_HOST y SP_APPLICATION_ID (y DATABRICKS_CLIENT_SECRET) y vuelva a ejecutar"
    continue
  else
    todo "Creando $vg"
    if [[ "$DRY_RUN" != "1" ]]; then
      id="$(az pipelines variable-group create "${AZ[@]}" --name "$vg" --authorize false \
        --variables DATABRICKS_HOST="$DATABRICKS_HOST" DATABRICKS_CLIENT_ID="$SP_APPLICATION_ID" \
        ${BUNDLE_CATALOG:+BUNDLE_CATALOG=$BUNDLE_CATALOG} --query id -o tsv)"
      if [[ -n "${DATABRICKS_CLIENT_SECRET:-}" ]]; then
        az pipelines variable-group variable create "${AZ[@]}" --group-id "$id" --name DATABRICKS_CLIENT_SECRET \
          --secret true --value "$DATABRICKS_CLIENT_SECRET" >/dev/null
        ok "DATABRICKS_CLIENT_SECRET guardado como secreto"
      else
        todo "Agregue DATABRICKS_CLIENT_SECRET (secreto 🔒) en la UI: Pipelines → Library → $vg"
      fi
    fi
  fi
  put VG "$vg" "$id"
done

# ---------------------------------------------------------------------------
log "4. Permisos de pipelines sobre variable groups y environments"
authorize() {  # authorize <variablegroup|environment> <resourceId> <pipelineName>...
  local type="$1" rid="$2"; shift 2
  [[ -z "$rid" ]] && return 0
  local items=() p
  for p in "$@"; do
    [[ -n "$(get PIPELINE "$p")" ]] && items+=("{\"id\": $(get PIPELINE "$p"), \"authorized\": true}")
  done
  [[ ${#items[@]} -eq 0 ]] && return 0   # bash 3.2 + set -u: no expandir un arreglo vacío
  local body
  body="{\"pipelines\": [$(IFS=,; echo "${items[*]}")]}"
  todo "$type $rid → $*"
  run rest --method patch --url "$ORG/$PROJECT/_apis/pipelines/pipelinePermissions/$type/$rid?$API" --body "$body"
}
authorize variablegroup "$(get VG databricks-staging)" fraud-mlops-ci fraud-mlops-cd-staging
authorize variablegroup "$(get VG databricks-prod)"    fraud-mlops-cd-prod
authorize environment   "$(get ENV databricks-staging)" fraud-mlops-cd-staging
authorize environment   "$(get ENV databricks-prod)"    fraud-mlops-cd-prod

# ---------------------------------------------------------------------------
has_policy() {  # has_policy <tipo> <rama>
  # Ojo: `az repos policy list --repository-id` sin --branch devuelve una lista vacía, así que se listan
  # todas las policies del proyecto y se filtra por repositorio y rama en la consulta.
  az repos policy list "${AZ[@]}" \
    --query "length([?type.displayName=='$1' && settings.scope[0].repositoryId=='$REPO_ID' && settings.scope[0].refName=='refs/heads/$2'])" -o tsv
}
ensure_policy() {  # ensure_policy <tipo> <rama> <comando az...>
  local type="$1" branch="$2"; shift 2
  if [[ "$(has_policy "$type" "$branch")" != "0" ]]; then
    ok "$branch: '$type' ya existe"
  else
    todo "$branch: creando '$type'"
    run "$@"
  fi
}
POL=("${AZ[@]}" --repository-id "$REPO_ID" --blocking true --enabled true)

log "5. Branch policies de main"
ensure_policy "Build" main \
  az repos policy build create "${POL[@]}" --branch main \
    --build-definition-id "$(get PIPELINE fraud-mlops-ci)" \
    --display-name "CI - pruebas y validación del bundle" \
    --manual-queue-only false --queue-on-source-update-only true --valid-duration 0
ensure_policy "Minimum number of reviewers" main \
  az repos policy approver-count create "${POL[@]}" --branch main \
    --minimum-approver-count "$MAIN_MIN_REVIEWERS" --creator-vote-counts "$ALLOW_SELF_APPROVAL" \
    --allow-downvotes false --reset-on-source-push true

log "6. Rama release y sus branch policies"
if [[ -z "$(az repos ref list "${AZ[@]}" -r "$REPO" --filter heads/release --query "[?name=='refs/heads/release'].name" -o tsv)" ]]; then
  if [[ "${CREATE_RELEASE_BRANCH:-0}" == "1" ]]; then
    main_sha="$(az repos ref list "${AZ[@]}" -r "$REPO" --filter heads/main --query "[?name=='refs/heads/main'].objectId | [0]" -o tsv)"
    todo "Creando rama release desde main ($main_sha)"
    run az repos ref create "${AZ[@]}" -r "$REPO" --name heads/release --object-id "$main_sha"
  else
    todo "La rama release no existe: créela desde main (o ejecute con CREATE_RELEASE_BRANCH=1) y vuelva a ejecutar"
    todo "Recomendado: después de mergear a main el PR del flujo de promoción (cd-prod.yml con trigger en release)"
    log "Listo (sin policies de release)"
    exit 0
  fi
fi
ensure_policy "Minimum number of reviewers" release \
  az repos policy approver-count create "${POL[@]}" --branch release \
    --minimum-approver-count "$RELEASE_MIN_REVIEWERS" --creator-vote-counts "$ALLOW_SELF_APPROVAL" \
    --allow-downvotes false --reset-on-source-push true
ensure_policy "Work item linking" release \
  az repos policy work-item-linking create "${POL[@]}" --branch release
ensure_policy "Require a merge strategy" release \
  az repos policy merge-strategy create "${POL[@]}" --branch release \
    --allow-rebase true --allow-squash false --allow-no-fast-forward false --allow-rebase-merge false

todo "Pendiente en la UI: Repos → Branches → release → Security → denegar 'Contribute' y 'Force push' (solo vía PR)"
log "Listo"
