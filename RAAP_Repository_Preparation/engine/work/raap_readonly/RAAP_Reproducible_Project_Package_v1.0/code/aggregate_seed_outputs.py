"""Deterministically concatenate seed-level campaign CSV files."""
from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", type=Path, required=True)
    parser.add_argument("--pattern", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--sort-by", default="rho,capacity,lam,seed",
                        help="comma-separated columns used when present")
    args = parser.parse_args()

    files = sorted(args.input_dir.glob(args.pattern))
    if not files:
        raise FileNotFoundError(f"no files match {args.input_dir / args.pattern}")
    frames = [pd.read_csv(path) for path in files]
    columns = list(frames[0].columns)
    if any(list(frame.columns) != columns for frame in frames[1:]):
        raise ValueError("seed files do not have identical schemas")
    result = pd.concat(frames, ignore_index=True).drop_duplicates()
    sort_columns = [name for name in args.sort_by.split(",") if name in result.columns]
    if sort_columns:
        result = result.sort_values(sort_columns, kind="stable")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    result.to_csv(args.output, index=False)
    print(f"Wrote {len(result)} rows from {len(files)} files to {args.output}.")


if __name__ == "__main__":
    main()
