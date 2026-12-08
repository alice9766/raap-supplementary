from __future__ import annotations

import argparse
import hashlib
from pathlib import Path

import pandas as pd


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def pct(value: float) -> str:
    return f"{float(value):.3f}%"


def num(value: float) -> str:
    return f"{float(value):.4f}"


def ci(row, prefix: str, percent: bool = False) -> str:
    format_value = pct if percent else num
    return (
        f"{format_value(row[f'{prefix}_mean'])} "
        f"[{format_value(row[f'{prefix}_ci95_low'])}, "
        f"{format_value(row[f'{prefix}_ci95_high'])}]"
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--revision-root", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    root = args.revision_root.resolve()
    output_dir = args.output_dir.resolve()
    result_dir = root / "results" / "c3"
    summary = pd.read_csv(result_dir / "c3_two_level_summary.csv").sort_values("rho")
    seed = pd.read_csv(result_dir / "c3_seed_comparison.csv").sort_values(["rho", "root_seed"])
    validation = result_dir / "c3_validation.json"
    output_dir.mkdir(parents=True, exist_ok=True)

    summary_out = output_dir / "RAAP_C3_TWO_LEVEL_SUMMARY_v1.csv"
    seed_out = output_dir / "RAAP_C3_TWO_LEVEL_SEED_COMPARISON_v1.csv"
    summary.to_csv(summary_out, index=False, float_format="%.17g")
    seed.to_csv(seed_out, index=False, float_format="%.17g")

    labels = {-0.4: "冲突（ρ=-0.4）", 0.0: "独立（ρ=0）", 0.4: "一致（ρ=0.4）"}
    lines = [
        "# RAAP C3：最优两档基准结果",
        "",
        "C3 在冻结的 121 点加切换点搜索上比较一档、至多两档与完整 RAAP；三类使用相同评分参数范围，并各自重新选择评分权重和底价。每个给定外层坐标下，两档类枚举分界排名并精确联合优化高低额度。",
        "",
        "## 选择样本结果",
        "",
        "| 环境 | 一档 J | 至多两档 J | 完整 RAAP J | 两档相对一档 D21 | 完整相对两档 D32 | 两档选为严格两档 | 完整类选为三档 |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for row in summary.itertuples(index=False):
        values = row._asdict()
        lines.append(
            "| {label} | {one} | {two} | {full} | {d21} | {d32} | {strict}/10 | {three}/10 |".format(
                label=labels[round(float(row.rho), 1)],
                one=num(row.one_level_selection_J_mean),
                two=num(row.up_to_two_levels_selection_J_mean),
                full=num(row.full_raap_selection_J_mean),
                d21=ci(values, "D21_relative_pct", percent=True),
                d32=ci(values, "D32_relative_pct", percent=True),
                strict=int(row.two_level_selected_strict_two_roots),
                three=int(row.full_raap_selected_three_level_roots),
            )
        )
    lines.extend([
        "",
        "括号为按根种子配对后得到的双侧 95% t 区间。绝对增益及 D31 同时保存在汇总 CSV 中。",
        "",
        "## 结果口径",
        "",
        "- D21 表示从统一额度增加到最优两档的边际价值；D32 表示从最优两档增加到完整 RAAP 的边际价值。",
        "- 候选库按一档 ⊆ 至多两档 ⊆ 完整 RAAP 构造，因此选择样本上的类别最大值保持嵌套排序。",
        "- 本阶段仍只使用原拟合与选择样本。0.5% 实用接近标准将在全部政策冻结后，使用新的共享确认样本判断。",
        "- 本阶段没有生成确认或风险样本，也没有修改论文正文。",
        "",
        "## 文件对应",
        "",
        f"- 汇总表：`{summary_out.name}`",
        f"- 逐重复表：`{seed_out.name}`",
        f"- C3 计算核验：`{validation.name}`（内部工作区）",
        "",
    ])
    report = output_dir / "RAAP_C3_TWO_LEVEL_RESULTS_v1.md"
    report.write_text("\n".join(lines), encoding="utf-8")
    print({
        "report": str(report),
        "report_sha256": sha256_file(report),
        "summary": str(summary_out),
        "summary_sha256": sha256_file(summary_out),
        "seed": str(seed_out),
        "seed_sha256": sha256_file(seed_out),
    })


if __name__ == "__main__":
    main()
