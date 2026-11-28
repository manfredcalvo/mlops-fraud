"""Preparación del workspace del instructor para la demo de Azure DevOps.

Crea (si no existen) los esquemas dev / stage / prod en el catálogo y otorga
permisos al service principal que usa Azure DevOps:
  - Unity Catalog: USE CATALOG + privilegios en los esquemas stage y prod.
  - Online store (proyecto Lakebase): CAN_USE, para que feature_engineering pueda
    publicar las feature tables. Si el store aún no existe (lo crea el notebook 02
    en la primera ejecución de dev), vuelva a ejecutar el script después.

Uso:
    pip install databricks-sdk
    python scripts/instructor/setup_workspace.py --profile <perfil> \
        --catalog <catálogo> --sp-application-id <application-id-del-SP> \
        [--online-store-name fraud-online-store]
"""

from __future__ import annotations

import argparse

from databricks.sdk import WorkspaceClient
from databricks.sdk.errors import NotFound, ResourceDoesNotExist
from databricks.sdk.service.catalog import PermissionsChange, Privilege, SecurableType

SCHEMAS = ["dev", "stage", "prod"]
SCHEMA_PRIVILEGES = [
    Privilege.USE_SCHEMA, Privilege.CREATE_TABLE, Privilege.CREATE_MODEL, Privilege.CREATE_FUNCTION,
    Privilege.CREATE_VOLUME, Privilege.SELECT, Privilege.MODIFY, Privilege.EXECUTE,
    Privilege.READ_VOLUME, Privilege.WRITE_VOLUME,
]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--profile", required=True)
    parser.add_argument("--catalog", required=True)
    parser.add_argument("--sp-application-id", help="Application ID del service principal de Azure DevOps")
    parser.add_argument("--online-store-name", default="fraud-online-store",
                        help="Online store (proyecto Lakebase) de la variable online_store_name del bundle")
    args = parser.parse_args()

    w = WorkspaceClient(profile=args.profile)
    print(f"Workspace: {w.config.host} | usuario: {w.current_user.me().user_name}")

    for schema in SCHEMAS:
        # Se consulta primero: si ya existe, la API de creación responde BadRequest (no ResourceAlreadyExists).
        try:
            w.schemas.get(f"{args.catalog}.{schema}")
            print(f"Ya existe {args.catalog}.{schema}")
        except NotFound:
            w.schemas.create(name=schema, catalog_name=args.catalog, comment=f"Workshop MLOps fraude - {schema}")
            print(f"Creado {args.catalog}.{schema}")

    if args.sp_application_id:
        sp = args.sp_application_id
        w.grants.update(
            securable_type=SecurableType.CATALOG.value, full_name=args.catalog,
            changes=[PermissionsChange(principal=sp, add=[Privilege.USE_CATALOG])],
        )
        for schema in ("stage", "prod"):
            w.grants.update(
                securable_type=SecurableType.SCHEMA.value, full_name=f"{args.catalog}.{schema}",
                changes=[PermissionsChange(principal=sp, add=SCHEMA_PRIVILEGES)],
            )
            print(f"Permisos otorgados a {sp} en {args.catalog}.{schema}")
        grant_online_store(w, args.online_store_name, sp)


def grant_online_store(w: WorkspaceClient, store: str, sp: str) -> None:
    """CAN_USE del SP sobre el online store. PATCH agrega el permiso sin reemplazar los existentes."""
    try:
        w.api_client.do(
            "PATCH", f"/api/2.0/permissions/database-projects/{store}",
            body={"access_control_list": [{"service_principal_name": sp, "permission_level": "CAN_USE"}]},
        )
        print(f"CAN_USE otorgado a {sp} en el online store {store}")
    except (NotFound, ResourceDoesNotExist):
        print(f"El online store {store} no existe todavía: ejecute 02_feature_engineering en dev y vuelva a ejecutar el script")


if __name__ == "__main__":
    main()
