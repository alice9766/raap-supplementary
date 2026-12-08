from __future__ import annotations

import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


def _config() -> dict:
    return json.loads((ROOT / "configs" / "c2_menu_cap_expansion_v1.json").read_text())


def test_budget_ladder_is_the_prespecified_nested_doubling() -> None:
    cfg = _config()
    observed = [
        (
            row["adaptive_parent_keep"],
            row["joint_partial_keep"],
            row["joint_finalists"],
        )
        for row in cfg["budget_levels"]
    ]
    assert observed == [(200, 900, 2000), (400, 1800, 4000), (800, 3600, 8000)]


def test_second_expansion_rule_is_locked_to_selection_results() -> None:
    cfg = _config()
    rule = cfg["adaptive_expansion"]
    assert rule["first_transition"] == ["current", "first_expansion"]
    assert rule["second_transition"] == ["first_expansion", "second_expansion"]
    assert rule[
        "enter_second_expansion_if_any_rho_mean_relative_improvement_exceeds_fraction"
    ] == 0.001
    assert rule["cap_activity_alone_triggers_expansion"] is False
    assert cfg["comparison"]["evaluation_split"] == "selection"


def test_confirmation_risk_and_manuscript_are_out_of_scope() -> None:
    cfg = _config()
    assert set(cfg["samples"]) == {"fit", "selection"}
    assert all(cfg["prohibitions"].values())
