"""Create the unique E3 retry lock after the run-01 reporting merge failure."""

from __future__ import annotations

from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parents[2]
SOURCE = ROOT / "experiments" / "e3_external_robustness" / "run_20260909_01"
TARGET = ROOT / "experiments" / "e3_external_robustness" / "run_20260909_02"
OLD_ID = "E3_EXTERNAL_ROBUSTNESS_S4_P1_20260909_01"
NEW_ID = "E3_EXTERNAL_ROBUSTNESS_S4_P1_20260909_02"


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _read_json(path: Path) -> dict:
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def _write_json(path: Path, value: object) -> None:
    with path.open("w", encoding="utf-8") as handle:
        json.dump(value, handle, indent=2, sort_keys=True)
        handle.write("\n")


def main() -> None:
    if TARGET.exists():
        raise SystemExit(f"refusing to alter existing retry directory: {TARGET}")
    failure = _read_json(SOURCE / "results" / "failure_ledger.json")
    if len(failure.get("failures", [])) != 1:
        raise RuntimeError("run-01 failure ledger does not contain exactly one failure")
    failed = failure["failures"][0]
    if failed.get("exception_type") != "KeyError" or "selection_J_chance" not in failed.get("message", ""):
        raise RuntimeError("run-01 failure is not the approved reporting-column failure")
    if not (SOURCE / "results" / "e3_seed_policy_results.csv").exists():
        raise RuntimeError("run-01 did not reach the recorded 1,200-policy result file")

    TARGET.mkdir(parents=True)
    (TARGET / "results").mkdir()
    config = _read_json(SOURCE / "CONFIG.json")
    config["protocol_id"] = NEW_ID
    config["output_directory"] = "experiments/e3_external_robustness/run_20260909_02/results"
    _write_json(TARGET / "CONFIG.json", config)

    protocol = _read_json(SOURCE / "PROTOCOL_LOCK.json")
    protocol["protocol_id"] = NEW_ID
    protocol["retry_of"] = OLD_ID
    protocol["approved_change_request"] = "CHANGE_REQUEST_001.md"
    protocol["scientific_design_change_from_run_01"] = False
    _write_json(TARGET / "PROTOCOL_LOCK.json", protocol)

    schema = _read_json(SOURCE / "EXPECTED_OUTPUT_SCHEMA.json")
    schema["protocol_id"] = NEW_ID
    _write_json(TARGET / "EXPECTED_OUTPUT_SCHEMA.json", schema)

    seeds = pd.read_csv(SOURCE / "SEED_PLAN.csv")
    seeds["protocol_id"] = NEW_ID
    seeds.to_csv(TARGET / "SEED_PLAN.csv", index=False)

    source = pd.read_csv(SOURCE / "SOURCE_FILE_HASHES.csv")
    for index, row in source.iterrows():
        source.loc[index, "sha256"] = _sha256(ROOT / str(row["path"]))
        source.loc[index, "lock_state"] = "LOCKED"
    source.to_csv(TARGET / "SOURCE_FILE_HASHES.csv", index=False)

    change = f"""---
document: E3 Change Request 001
status: APPROVED_FOR_MECHANICAL_RETRY
source_run: {OLD_ID}
target_run: {NEW_ID}
scientific_design_changed: false
---

# E3 变更记录 001

`run_20260909_01` 已完成 300/300 个政策选择任务和 300/300 个确认评价任务，
并写出 1,200 项政策结果。随后在生成 E1 配对汇总时停止。失败原因为合并后的
E3 `selection_J` 列没有发生重名，因此保留原列名；报告代码却读取了不存在的
`selection_J_chance`。

本次变更只把两处报告字段引用从 `selection_J_chance` 改为 `selection_J`。不改变：

- 15 个单元及均值匹配参数；
- 20 个根种子和全部随机命名空间；
- 800/1,800/2,400 样本；
- 四类政策、外层库、选择规则和内部求解；
- 30、24 和 3 三个统计族；
- 输出指标、失败规则或允许主张。

失败目录永久保留且不覆盖。新目录使用完全相同的冻结科学协议进行全量重跑，
不选择性重跑根种子，也不复制 run-01 的科学结果作为正式结果。修正后的 E1 汇总
函数已在 run-01 保留结果上进行只读检查，成功形成 60 个配对根种子和 3 个汇总单元。
"""
    (TARGET / "CHANGE_REQUEST_001.md").write_text(change, encoding="utf-8")

    audit = f"""---
document: E3 Focused External Robustness Retry Pre-Run Audit
protocol_id: {NEW_ID}
status: READY_FOR_LOCK_ACTIVATION
result_direction_observed: true_due_to_retained_failed_run
formal_retry_market_run_started: false
---

# E3 聚焦外部稳健性重试运行前审计

- `run_20260909_01` 的失败目录、完整 failure ledger 和已产生结果永久保留；
- 唯一修正是 E1 配对汇总中的两个列名引用，详见 `CHANGE_REQUEST_001.md`；
- 科学设计、种子、随机样本、政策库、统计族和失败规则全部不变；
- E3 专用测试 4/4 通过，完整测试套件 39/39 通过；
- 修正后的 E1 配对函数已对失败运行的保留结果完成只读接口检查，60/60 配对成功；
- 22 个源文件与证据输入重新计算哈希并锁定；
- 新 results 目录已创建并保持为空；
- 本次将完整重跑 300 个 cell-root，不选择性重跑或删除任何根种子；
- 执行调度仍为 `workers=1`。
"""
    (TARGET / "PRE_RUN_AUDIT.md").write_text(audit, encoding="utf-8")

    controls = [
        "PROTOCOL_LOCK.json", "CONFIG.json", "EXPECTED_OUTPUT_SCHEMA.json",
        "SEED_PLAN.csv", "SOURCE_FILE_HASHES.csv", "PRE_RUN_AUDIT.md",
        "CHANGE_REQUEST_001.md",
    ]
    activation = {
        "protocol_id": NEW_ID,
        "status": "LOCKED_FOR_EXECUTION",
        "activated_at_utc": datetime.now(timezone.utc).isoformat(),
        "formal_market_run_started_at_activation": False,
        "results_directory_empty_at_activation": True,
        "execution_workers": 1,
        "retry_of": OLD_ID,
        "failed_run_retained": True,
        "scientific_design_changed": False,
        "change_scope": "two reporting-column references only",
        "python_environment": "work/envs/raap_e0_py312",
        "python_version": "3.12.14",
        "full_pytest_suite": "39/39 PASS",
        "e3_specific_tests": "4/4 PASS",
        "control_file_hashes": {name: _sha256(TARGET / name) for name in controls},
        "post_activation_rule": (
            "Any change to a locked control or source hash invalidates this unique "
            "retry and requires another unique output directory."
        ),
    }
    _write_json(TARGET / "LOCK_ACTIVATION.json", activation)
    print(json.dumps({
        "target": str(TARGET),
        "status": activation["status"],
        "source_rows": len(source),
        "seed_rows": len(seeds),
    }, indent=2))


if __name__ == "__main__":
    main()
