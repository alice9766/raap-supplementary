"""Write the isolated Step-4.5.4 checksum inventory."""

from __future__ import annotations

import hashlib
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "V8_OMEGA_STEP_4_5_4_SHA256.txt"
EXPLICIT = (
    ROOT / "README.md",
    ROOT / "Makefile",
    ROOT / "V7_vs_V8_omega0_validation.csv",
    ROOT / "validation_report.md",
    ROOT / "sparse_vs_generic_lp_validation.csv",
    ROOT / "sparse_vs_generic_lp_report.md",
    ROOT / "GATE2_REPORT.md",
    ROOT / "GATE2_REPORT.json",
    ROOT / "code" / "run_omega_sensitivity.py",
    ROOT / "code" / "write_omega_checksums.py",
    ROOT / "code" / "src" / "ecr_raap" / "objective_omega.py",
    ROOT / "code" / "src" / "ecr_raap" / "exceedance.py",
    ROOT / "code" / "src" / "ecr_raap" / "quota_solver_omega.py",
    ROOT / "code" / "src" / "ecr_raap" / "sparse_solver_omega.py",
    ROOT / "code" / "src" / "ecr_raap" / "optimize_omega.py",
    ROOT / "code" / "src" / "ecr_raap" / "baselines_omega.py",
    ROOT / "code" / "tests" / "test_v7_vs_v8_omega0.py",
    ROOT / "code" / "tests" / "test_sparse_vs_generic_lp_omega.py",
    ROOT / "code" / "tests" / "test_gate2_omega.py",
)


def main() -> None:
    files = set(EXPLICIT)
    files.update(
        path
        for path in (ROOT / "data" / "omega_sensitivity").rglob("*")
        if path.is_file()
    )
    missing = [path for path in files if not path.exists()]
    if missing:
        raise FileNotFoundError(f"missing checksum targets: {missing}")
    lines = []
    for path in sorted(files):
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        lines.append(f"{digest}  {path.relative_to(ROOT).as_posix()}")
    OUTPUT.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Wrote {len(lines)} checksums to {OUTPUT.name}.")


if __name__ == "__main__":
    main()
