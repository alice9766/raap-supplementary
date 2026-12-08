from __future__ import annotations

from dataclasses import dataclass
import json
import os
from pathlib import Path
from typing import Any


def project_root(start: Path | None = None) -> Path:
    """Locate the package root by AUTHORITATIVE_VERSION.txt or an environment override."""
    override = os.environ.get("RAAP_GATE0_ROOT")
    if override:
        root = Path(override).expanduser().resolve()
        if not (root / "AUTHORITATIVE_VERSION.txt").is_file():
            raise FileNotFoundError(f"RAAP_GATE0_ROOT is not a Gate-0 package: {root}")
        return root
    here = (start or Path(__file__)).resolve()
    for candidate in [here, *here.parents]:
        if (candidate / "AUTHORITATIVE_VERSION.txt").is_file():
            return candidate
    raise FileNotFoundError("Could not locate RAAP_GATE0_INPUT root")


def _read_json(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


@dataclass(frozen=True)
class Gate0Config:
    root: Path
    model: dict[str, Any]
    search: dict[str, Any]
    sampling: dict[str, Any]
    headline: dict[str, Any]
    omega_sensitivity: dict[str, Any]
    score_quality: dict[str, Any]
    certification: dict[str, Any]
    campaigns: dict[str, Any]


def load_gate0_config(root: Path | None = None) -> Gate0Config:
    package_root = (root or project_root()).resolve()
    cfg = package_root / "configs"
    return Gate0Config(
        root=package_root,
        model=_read_json(cfg / "model.json"),
        search=_read_json(cfg / "search.json"),
        sampling=_read_json(cfg / "sampling.json"),
        headline=_read_json(cfg / "headline.json"),
        omega_sensitivity=_read_json(cfg / "omega_sensitivity.json"),
        score_quality=_read_json(cfg / "score_quality.json"),
        certification=_read_json(cfg / "certification_protocol.json"),
        campaigns=_read_json(cfg / "campaigns" / "campaigns_A_D_lock.json"),
    )
