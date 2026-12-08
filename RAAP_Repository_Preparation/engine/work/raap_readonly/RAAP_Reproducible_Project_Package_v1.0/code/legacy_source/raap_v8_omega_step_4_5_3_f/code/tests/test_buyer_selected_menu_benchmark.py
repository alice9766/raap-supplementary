"""Fast invariance checks for the reported buyer-selected menu benchmark."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np


CODE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(CODE))
sys.path.insert(0, str(CODE / "src"))

from ecr_raap.baseline_posted_menu import (  # noqa: E402
    choose_from_bundles,
    menu_total_prices,
    prune_strictly_dominated_bundles,
)
from run_buyer_selected_menu_benchmark import menu_search  # noqa: E402


def main() -> None:
    search = menu_search("audit")
    assert search.threshold_points == 61
    assert search.refine_steps == (0.25, 0.125, 0.0625)

    thresholds = np.asarray([2.0, 4.0])
    allowances = np.asarray([1.0, 3.0])
    prices = menu_total_prices(thresholds, allowances)
    values = np.asarray([0.0, 2.5, 5.0])
    chosen = choose_from_bundles(values, allowances, prices)
    assert chosen.tolist() == [0, 1, 2]

    d = np.asarray([1.0, 2.0, 3.0])
    p = np.asarray([2.0, 5.0, 4.0])
    before = choose_from_bundles(values, d, p)
    kept_d, kept_p = prune_strictly_dominated_bundles(d, p)
    after = choose_from_bundles(values, kept_d, kept_p)
    assert np.allclose(
        np.concatenate(([0.0], d))[before],
        np.concatenate(([0.0], kept_d))[after],
    )
    print("buyer-selected menu benchmark tests: PASS")


if __name__ == "__main__":
    main()

