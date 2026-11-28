"""Helpers para Model Serving: despliegue canary (Champion/Challenger), promoción y rollback."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import timedelta


@dataclass(frozen=True)
class ServedVersion:
    name: str  # nombre del served entity dentro del endpoint
    version: str
    traffic: int


def plan_traffic(champion_version: str | None, challenger_version: str | None, canary_pct: int) -> list[ServedVersion]:
    """Define qué versiones se sirven y con qué % de tráfico.

    - Sin Champion -> la versión nueva recibe 100 % (primer despliegue).
    - Champion y Challenger -> canary: Challenger recibe `canary_pct` %.
    - Solo Champion -> 100 % Champion (promoción completada o rollback).
    """
    if not 0 <= canary_pct <= 100:
        raise ValueError("canary_pct debe estar entre 0 y 100")
    if champion_version is None and challenger_version is None:
        raise ValueError("Se requiere al menos una versión para servir")
    if champion_version is None:
        return [ServedVersion("champion", str(challenger_version), 100)]
    if challenger_version is None or str(challenger_version) == str(champion_version):
        return [ServedVersion("champion", str(champion_version), 100)]
    return [
        ServedVersion("champion", str(champion_version), 100 - canary_pct),
        ServedVersion("challenger", str(challenger_version), canary_pct),
    ]


def deploy_endpoint(
    w,
    endpoint_name: str,
    model_name: str,
    plan: list[ServedVersion],
    workload_size: str = "Small",
    timeout_minutes: int = 45,
):  # pragma: no cover - requiere un workspace
    """Crea o actualiza el endpoint con las versiones/tráfico de `plan` (sin downtime)."""
    from databricks.sdk.errors import NotFound
    from databricks.sdk.service.serving import (
        EndpointCoreConfigInput,
        Route,
        ServedEntityInput,
        TrafficConfig,
    )

    served = [
        ServedEntityInput(
            name=sv.name,
            entity_name=model_name,
            entity_version=sv.version,
            workload_size=workload_size,
            scale_to_zero_enabled=True,
        )
        for sv in plan
    ]
    traffic = TrafficConfig(routes=[Route(served_model_name=sv.name, traffic_percentage=sv.traffic) for sv in plan])
    timeout = timedelta(minutes=timeout_minutes)

    try:
        w.serving_endpoints.get(endpoint_name)
        exists = True
    except NotFound:
        exists = False

    if exists:
        return w.serving_endpoints.update_config_and_wait(
            name=endpoint_name, served_entities=served, traffic_config=traffic, timeout=timeout
        )
    return w.serving_endpoints.create_and_wait(
        name=endpoint_name,
        config=EndpointCoreConfigInput(name=endpoint_name, served_entities=served, traffic_config=traffic),
        timeout=timeout,
    )


def enable_inference_table(w, endpoint_name: str, catalog: str, schema: str):  # pragma: no cover
    """Activa la inference table del AI Gateway (payloads de request/response en UC)."""
    from databricks.sdk.service.serving import AiGatewayInferenceTableConfig

    return w.serving_endpoints.put_ai_gateway(
        name=endpoint_name,
        inference_table_config=AiGatewayInferenceTableConfig(
            catalog_name=catalog,
            schema_name=schema,
            table_name_prefix=endpoint_name.replace("-", "_"),
            enabled=True,
        ),
    )
