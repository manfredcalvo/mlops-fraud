"""Reglas de validación de modelos (puras, sin dependencias de Databricks).

Las usa el notebook `04_validacion` (tarea *evaluation* del deployment job) para
decidir si una versión nueva puede recibir el alias `Challenger`.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np


@dataclass
class ValidationReport:
    checks: dict[str, bool] = field(default_factory=dict)
    details: dict[str, str] = field(default_factory=dict)

    def add(self, name: str, passed: bool, detail: str = "") -> None:
        self.checks[name] = bool(passed)
        self.details[name] = detail

    @property
    def passed(self) -> bool:
        return bool(self.checks) and all(self.checks.values())

    @property
    def failures(self) -> list[str]:
        return [k for k, v in self.checks.items() if not v]

    def summary(self) -> str:
        lines = []
        for name, ok in self.checks.items():
            lines.append(f"[{'OK' if ok else 'FALLA'}] {name}: {self.details.get(name, '')}")
        return "\n".join(lines)


def binary_metrics(y_true, y_pred) -> dict[str, float]:
    """Precision / recall / F1 / accuracy para etiquetas 0/1."""
    y_true = np.asarray(y_true).astype(int)
    y_pred = np.asarray(y_pred).astype(int)
    tp = int(((y_true == 1) & (y_pred == 1)).sum())
    fp = int(((y_true == 0) & (y_pred == 1)).sum())
    fn = int(((y_true == 1) & (y_pred == 0)).sum())
    tn = int(((y_true == 0) & (y_pred == 0)).sum())
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    accuracy = (tp + tn) / max(len(y_true), 1)
    return {"precision": precision, "recall": recall, "f1": f1, "accuracy": accuracy}


def check_thresholds(metrics: dict[str, float], minimums: dict[str, float], report: ValidationReport) -> None:
    for name, minimum in minimums.items():
        value = metrics.get(name)
        ok = value is not None and value >= minimum
        report.add(f"min_{name}", ok, f"{name}={value if value is None else round(value, 4)} (mínimo {minimum})")


def check_slice_gap(slice_recalls: dict[str, float], max_gap: float, report: ValidationReport) -> None:
    """La diferencia de recall entre segmentos (p.ej. canal) no debe superar `max_gap`."""
    if not slice_recalls:
        report.add("slice_recall_gap", False, "sin segmentos para evaluar")
        return
    gap = max(slice_recalls.values()) - min(slice_recalls.values())
    detail = ", ".join(f"{k}={v:.3f}" for k, v in sorted(slice_recalls.items()))
    report.add("slice_recall_gap", gap <= max_gap, f"gap={gap:.3f} (máximo {max_gap}) -> {detail}")


def check_against_champion(
    challenger: dict[str, float],
    champion: dict[str, float] | None,
    metric: str,
    tolerance: float,
    report: ValidationReport,
) -> None:
    """El Challenger debe ser al menos tan bueno como el Champion (menos `tolerance`)."""
    if champion is None:
        report.add("vs_champion", True, "no existe Champion: primera versión del modelo")
        return
    chal, champ = challenger[metric], champion[metric]
    report.add(
        "vs_champion",
        chal >= champ - tolerance,
        f"{metric}: challenger={chal:.4f} vs champion={champ:.4f} (tolerancia {tolerance})",
    )
