"""Preparación del workspace del instructor para la demo de Azure DevOps.

Crea (si no existen) los esquemas dev / stage / prod en el catálogo y otorga
permisos al service principal que usa Azure DevOps.

Uso:
    pip install databricks-sdk
    python scripts/instructor/setup_workspace.py --profile <perfil> \
        --catalog lab_user --sp-application-id <application-id-del-SP>
"""

from __future__ import annotations

import argparse

from databricks.sdk import WorkspaceClient
from databricks.sdk.errors import NotFound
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
    parser.add_argument("--catalog", default="lab_user")
    parser.add_argument("--sp-application-id", help="Application ID del service principal de Azure DevOps")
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


if __name__ == "__main__":
    main()
